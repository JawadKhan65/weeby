import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def _wait_for_devtools(
    debugging_port: int, chrome_process: subprocess.Popen, timeout_seconds: int = 25
) -> None:
    """Wait until Chrome DevTools endpoint is reachable or fail clearly."""
    version_url = f"http://127.0.0.1:{debugging_port}/json/version"
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        if chrome_process.poll() is not None:
            raise RuntimeError(
                "[log] Chrome exited before DevTools became available. "
                "[log] Check startup flags and profile directory."
            )

        try:
            with urllib.request.urlopen(version_url, timeout=1.5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass

        time.sleep(0.5)

    raise RuntimeError(
        f"[log] DevTools endpoint did not become ready within {timeout_seconds}s: {version_url}"
    )


def _find_chrome_executable() -> str:
    candidate_paths = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]

    for chrome_path in candidate_paths:
        if os.path.isfile(chrome_path):
            return chrome_path

    raise RuntimeError(
        "Chrome executable not found in standard install locations. "
        "Install Chrome or update launch path."
    )


def launch_chrome_profile(profile_name: str = "MCPProfile", debugging_port: int = 9222):
    """Launch Chrome with a persistent automation user-data-dir.

    Note: Copying sessions from your normal Chrome profile is unreliable because
    modern Chrome protects login tokens. Use this profile and log in once.
    """
    if not profile_name:
        profile_name = "MCPProfile"

    chrome_path = _find_chrome_executable()
    automation_user_data_dir = str(
        Path(os.path.expandvars(r"%LOCALAPPDATA%")) / "weeby" / "chrome-mcp-user-data"
    )
    os.makedirs(automation_user_data_dir, exist_ok=True)

    # Ensure remote debugging port binding is stable across runs.
    subprocess.run(
        ["taskkill", "/IM", "chrome.exe", "/F"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    launch_args = [
        chrome_path,
        f"--user-data-dir={automation_user_data_dir}",
        f"--profile-directory={profile_name}",
        f"--remote-debugging-port={debugging_port}",
        "--remote-debugging-address=127.0.0.1",
        "--remote-allow-origins=*",
        "--no-first-run",
    ]

    print(f"[log] Launching Chrome from: {automation_user_data_dir}")
    print(f"[log] Using profile: {profile_name}")

    chrome_process = subprocess.Popen(launch_args)
    _wait_for_devtools(debugging_port=debugging_port, chrome_process=chrome_process)

    print(f"[log] DevTools endpoint is ready on 127.0.0.1:{debugging_port}")
    print(f"[log] Persistent profile data dir: {automation_user_data_dir}")
    return chrome_process


if __name__ == "__main__":
    chrome = launch_chrome_profile("MCPProfile", debugging_port=9222)
    print(f"Chrome launched with PID: {chrome.pid}")
