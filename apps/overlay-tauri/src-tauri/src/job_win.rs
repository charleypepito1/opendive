//! Cross-platform process-tree guard for the OpenDive daemon sidecar.
//!
//! - On Windows, attaches the spawned daemon child to an anonymous Job Object
//!   configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so closing the handle
//!   or crashing the Tauri host terminates the entire process tree
//!   (`opendive.exe`, `whisper-server.exe`, `llama-server.exe`) in kernel space.
//! - On Unix (macOS / Linux), places the spawned daemon into its own process
//!   group (`process_group(0)`) and sends `SIGKILL` to `-pgid` if graceful
//!   stdin-EOF teardown times out.

use std::process::{Child, Command};

/// Configure `cmd` before `spawn()` so the sidecar leads its own process group on Unix.
pub fn configure_command_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};

    pub const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: u32,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: u32,
        pub affinity: usize,
        pub priority_class: u32,
        pub scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct JobObjectExtendedLimitInformation {
        pub basic_limit_information: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateJobObjectW(attrs: *const c_void, name: *const u16) -> *mut c_void;
        pub fn SetInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        pub fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        pub fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub unsafe fn create_and_assign_job(process_handle: *mut c_void) -> *mut c_void {
        let job = CreateJobObjectW(null(), null());
        if job.is_null() {
            return null_mut();
        }
        let mut info: JobObjectExtendedLimitInformation = zeroed();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok_info = SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
            size_of::<JobObjectExtendedLimitInformation>() as u32,
        );
        if ok_info == 0 || AssignProcessToJobObject(job, process_handle) == 0 {
            let _ = CloseHandle(job);
            return null_mut();
        }
        job
    }
}

#[cfg(unix)]
mod unix_pg {
    pub const SIGKILL: i32 = 9;

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub fn kill_process_group(pgid: i32) -> bool {
        if pgid <= 0 {
            return false;
        }
        unsafe { kill(-pgid, SIGKILL) == 0 }
    }
}

/// Lifetime guard owning the Windows Job Object or Unix child PGID for `DaemonSidecar`.
pub struct ProcessJobGuard {
    #[cfg(windows)]
    job: *mut std::ffi::c_void,
    #[cfg(unix)]
    pgid: i32,
}

#[cfg(windows)]
unsafe impl Send for ProcessJobGuard {}
#[cfg(windows)]
unsafe impl Sync for ProcessJobGuard {}

impl ProcessJobGuard {
    /// Attach the guard to a freshly spawned daemon child process.
    pub fn attach(child: &Child) -> Self {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let raw = child.as_raw_handle() as *mut std::ffi::c_void;
            let job = unsafe { win32::create_and_assign_job(raw) };
            Self { job }
        }
        #[cfg(unix)]
        {
            let pid = i32::try_from(child.id()).unwrap_or(0);
            Self {
                pgid: if pid > 0 { pid } else { 0 },
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = child;
            Self {}
        }
    }

    /// Force-terminate the entire process tree (Job Object on Windows, `-pgid` `SIGKILL` on Unix).
    pub fn kill_tree(&self) {
        #[cfg(windows)]
        {
            if !self.job.is_null() {
                unsafe {
                    let _ = win32::TerminateJobObject(self.job, 1);
                }
            }
        }
        #[cfg(unix)]
        {
            let _ = unix_pg::kill_process_group(self.pgid);
        }
    }

    #[cfg(unix)]
    pub fn pgid(&self) -> Option<i32> {
        (self.pgid > 0).then_some(self.pgid)
    }
}

impl Drop for ProcessJobGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if !self.job.is_null() {
                unsafe {
                    let _ = win32::CloseHandle(self.job);
                }
                self.job = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn unix_process_group_guard_kills_child_and_subshell_tree() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "sleep 30 & wait"]);
        configure_command_process_group(&mut cmd);
        let mut child = cmd.spawn().expect("spawn sh child");
        let guard = ProcessJobGuard::attach(&child);
        assert_eq!(guard.pgid(), i32::try_from(child.id()).ok());

        guard.kill_tree();
        let status = child.wait().expect("wait killed child");
        assert!(!status.success());
    }

    #[cfg(windows)]
    #[test]
    fn windows_job_guard_struct_size_and_attach() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            std::mem::size_of::<win32::JobObjectExtendedLimitInformation>(),
            144
        );
        let mut cmd = Command::new("cmd");
        cmd.args(["/C", "ping -n 10 127.0.0.1 >nul"]);
        let mut child = cmd.spawn().expect("spawn cmd child");
        let guard = ProcessJobGuard::attach(&child);
        assert!(!guard.job.is_null());
        drop(guard);
        let _ = child.wait();
    }
}
