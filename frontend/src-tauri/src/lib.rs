use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
};
use tauri::{AppHandle, Manager, RunEvent, State};

#[derive(Clone, Debug, Deserialize)]
struct Handshake {
    port: u16,
    token: String,
    protocol: u8,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeInfo {
    base_url: String,
    token: String,
    protocol: u8,
}

#[derive(Default)]
struct BackendProcess {
    child: Option<Child>,
    runtime: Option<RuntimeInfo>,
}

struct BackendState(Mutex<BackendProcess>);

fn executable_name() -> &'static str {
    if cfg!(target_os = "windows") { "ros-data-tools-backend.exe" } else { "ros-data-tools-backend" }
}

fn find_packaged_backend(app: &AppHandle) -> Result<PathBuf, String> {
    if let Ok(value) = std::env::var("ROS_TOOLS_BACKEND") {
        let path = PathBuf::from(value);
        if path.is_file() { return Ok(path); }
    }
    let resource_dir = app.path().resource_dir().map_err(|error| error.to_string())?;
    let directories = [resource_dir.join("binaries"), resource_dir, PathBuf::from("src-tauri/binaries")];
    for directory in directories {
        if !directory.is_dir() { continue; }
        let entries = fs::read_dir(&directory).map_err(|error| error.to_string())?;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("ros-data-tools-backend") && entry.path().is_file() {
                return Ok(entry.path());
            }
        }
    }
    Err(format!("Python sidecar not found ({})", executable_name()))
}

fn drain<R: std::io::Read + Send + 'static>(reader: BufReader<R>, stream: &'static str) {
    thread::spawn(move || {
        for line in reader.lines().map_while(Result::ok) {
            eprintln!("[backend {stream}] {line}");
        }
    });
}

#[tauri::command]
fn start_backend(app: AppHandle, state: State<'_, BackendState>) -> Result<RuntimeInfo, String> {
    let mut guard = state.0.lock().map_err(|_| "Backend state lock is poisoned")?;
    if let Some(runtime) = &guard.runtime { return Ok(runtime.clone()); }
    let executable = find_packaged_backend(&app)?;
    let mut child = Command::new(executable)
        .env("ROS_TOOLS_PORT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("Unable to start Python sidecar: {error}"))?;
    let stdout = child.stdout.take().ok_or("Unable to capture sidecar stdout")?;
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|error| error.to_string())?;
    let handshake: Handshake = serde_json::from_str(line.trim())
        .map_err(|error| format!("Invalid sidecar handshake: {error}: {line}"))?;
    if handshake.protocol != 1 || handshake.port == 0 {
        let _ = child.kill();
        return Err("Unsupported sidecar protocol".to_string());
    }
    drain(reader, "stdout");
    if let Some(stderr) = child.stderr.take() { drain(BufReader::new(stderr), "stderr"); }
    let runtime = RuntimeInfo {
        base_url: format!("http://127.0.0.1:{}", handshake.port),
        token: handshake.token,
        protocol: handshake.protocol,
    };
    guard.child = Some(child);
    guard.runtime = Some(runtime.clone());
    Ok(runtime)
}

#[tauri::command]
fn stop_backend(state: State<'_, BackendState>) -> Result<(), String> {
    let mut guard = state.0.lock().map_err(|_| "Backend state lock is poisoned")?;
    if let Some(mut child) = guard.child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    guard.runtime = None;
    Ok(())
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(BackendState(Mutex::new(BackendProcess::default())))
        .invoke_handler(tauri::generate_handler![start_backend, stop_backend])
        .build(tauri::generate_context!())
        .expect("error while building ROS Data Tools");
    app.run(|handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = handle.state::<BackendState>();
            if let Ok(mut guard) = state.0.lock() {
                if let Some(mut child) = guard.child.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
    });
}
