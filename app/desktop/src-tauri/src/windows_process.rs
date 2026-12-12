// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

//! Backend process launch through `CreateProcessW`.
//!
//! Windows refuses to load a DLL whose full path nears `MAX_PATH`, even with long
//! paths enabled, unless the path has the `\\?\` prefix. The frozen backend derives
//! its library paths from its own executable path, so it has to be started with
//! the prefixed form. `std::process::Command` removes that prefix from any path
//! shorter than `MAX_PATH`, so it cannot be used for this.

use std::{
    ffi::{OsStr, OsString},
    fs::File,
    io,
    os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::Path,
};

use windows_sys::Win32::{
    Foundation::{SetHandleInformation, HANDLE_FLAG_INHERIT, WAIT_OBJECT_0, WAIT_TIMEOUT},
    System::Threading::{
        CreateProcessW, GetExitCodeProcess, TerminateProcess, WaitForSingleObject,
        CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, INFINITE, PROCESS_INFORMATION,
        STARTF_USESTDHANDLES, STARTUPINFOW,
    },
};

pub struct WindowsProcess {
    handle: OwnedHandle,
    id: u32,
}

impl WindowsProcess {
    /// Starts `executable` with exactly the given path text, without a console.
    /// The environment is inherited plus `environment`; stdout and stderr go to
    /// `output`. Arguments must not contain quotes or end in a backslash.
    pub fn spawn(
        executable: &Path,
        arguments: &[&OsStr],
        current_dir: &Path,
        environment: &[(&str, &OsStr)],
        output: &File,
    ) -> io::Result<Self> {
        let application = wide_null(executable.as_os_str());
        let current_dir = wide_null(current_dir.as_os_str());

        let mut command_line = Vec::new();
        for part in std::iter::once(executable.as_os_str()).chain(arguments.iter().copied()) {
            if !command_line.is_empty() {
                command_line.push(u16::from(b' '));
            }
            command_line.push(u16::from(b'"'));
            command_line.extend(part.encode_wide());
            command_line.push(u16::from(b'"'));
        }
        command_line.push(0);

        let inherited = std::env::vars_os().filter(|(key, _)| {
            !environment
                .iter()
                .any(|(name, _)| key.eq_ignore_ascii_case(name))
        });
        let added = environment
            .iter()
            .map(|(name, value)| (OsString::from(name), value.to_os_string()));
        let mut block = Vec::new();
        for (key, value) in inherited.chain(added) {
            block.extend(key.encode_wide());
            block.push(u16::from(b'='));
            block.extend(value.encode_wide());
            block.push(0);
        }
        block.push(0);

        // Only this duplicate is inheritable, and it closes when the call returns.
        let output = output.try_clone()?;
        let output_handle = output.as_raw_handle();
        // SAFETY: the handle belongs to `output`, which is alive until the end.
        if unsafe { SetHandleInformation(output_handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) }
            == 0
        {
            return Err(io::Error::last_os_error());
        }

        // SAFETY: both structures are plain C data for which zero is a valid value.
        let mut startup: STARTUPINFOW = unsafe { std::mem::zeroed() };
        let mut created: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        startup.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdOutput = output_handle;
        startup.hStdError = output_handle;

        // SAFETY: every string is nul-terminated and outlives the call, and the
        // environment block is UTF-16 as CREATE_UNICODE_ENVIRONMENT declares.
        if unsafe {
            CreateProcessW(
                application.as_ptr(),
                command_line.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
                block.as_ptr().cast(),
                current_dir.as_ptr(),
                &startup,
                &mut created,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }

        // SAFETY: on success the call returns two handles that this code owns.
        let (handle, _thread) = unsafe {
            (
                OwnedHandle::from_raw_handle(created.hProcess),
                OwnedHandle::from_raw_handle(created.hThread),
            )
        };
        Ok(Self {
            handle,
            id: created.dwProcessId,
        })
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    /// Returns the exit code once the process has ended.
    pub fn try_wait(&mut self) -> io::Result<Option<u32>> {
        self.wait_for(0)
    }

    pub fn wait(&mut self) -> io::Result<Option<u32>> {
        self.wait_for(INFINITE)
    }

    pub fn kill(&mut self) -> io::Result<()> {
        // SAFETY: the process handle is owned by `self`.
        if unsafe { TerminateProcess(self.handle.as_raw_handle(), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn wait_for(&mut self, milliseconds: u32) -> io::Result<Option<u32>> {
        let handle = self.handle.as_raw_handle();
        // SAFETY: the process handle is owned by `self`.
        match unsafe { WaitForSingleObject(handle, milliseconds) } {
            WAIT_TIMEOUT => Ok(None),
            WAIT_OBJECT_0 => {
                let mut code = 0;
                // SAFETY: as above, and `code` is a valid output location.
                if unsafe { GetExitCodeProcess(handle, &mut code) } == 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(Some(code))
            }
            _ => Err(io::Error::last_os_error()),
        }
    }
}

fn wide_null(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain(std::iter::once(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use uuid::Uuid;

    #[test]
    fn child_keeps_the_extended_length_path_environment_and_output() {
        const PROBE: &str = "DILIGENT_LAUNCH_PROBE";
        // The launched copy of this test binary reports how it was started.
        if std::env::var_os(PROBE).is_some() {
            println!("launched as {}", std::env::current_exe().unwrap().display());
            return;
        }
        let executable = fs::canonicalize(std::env::current_exe().unwrap()).unwrap();
        assert!(executable.to_string_lossy().starts_with(r"\\?\"));
        let log_path = std::env::temp_dir().join(format!("diligent-launch-{}", Uuid::new_v4()));
        let log = File::create(&log_path).unwrap();
        let mut child = WindowsProcess::spawn(
            &executable,
            &[
                OsStr::new("--exact"),
                OsStr::new(
                    "windows_process::tests::child_keeps_the_extended_length_path_environment_and_output",
                ),
                OsStr::new("--nocapture"),
            ],
            &std::env::temp_dir(),
            &[(PROBE, OsStr::new("1"))],
            &log,
        )
        .unwrap();
        assert_eq!(child.wait().unwrap(), Some(0));
        drop(log);
        let output = fs::read_to_string(&log_path).unwrap();
        assert!(
            output.contains(&format!("launched as {}", executable.display())),
            "{output}"
        );
        fs::remove_file(log_path).unwrap();
    }
}
