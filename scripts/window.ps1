# Puts the game's window in the asked state as soon as it appears: maximized (the title bar, and with it the
# VICTORY_CAPTION_STATS figures, stays visible) or borderless (the size of its monitor, no title bar). Each window
# is set once, so a window the player changes later is left as it is. The title may start itself again
# (XLaunchNewGame: a new victory.exe), so it keeps watching until no game process has been left for 30 seconds,
# or for -Seconds at most.
#   .\window.ps1                       maximize victory.exe's window
#   .\window.ps1 -Mode borderless
param(
    [ValidateSet('maximized', 'borderless')][string]$Mode = 'maximized',
    [string[]]$Names = @('victory'),
    [int]$Seconds = 900
)
Add-Type @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class GameWin {
    public delegate bool EnumProc(IntPtr h, IntPtr l);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] public struct MONITORINFO { public int cbSize; public RECT rcMonitor, rcWork; public uint dwFlags; }
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr l);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
    [DllImport("user32.dll")] public static extern int GetWindowTextLengthW(IntPtr h);
    [DllImport("user32.dll")] public static extern IntPtr GetWindow(IntPtr h, uint c);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] public static extern IntPtr MonitorFromWindow(IntPtr h, uint flags);
    [DllImport("user32.dll")] public static extern bool GetMonitorInfo(IntPtr m, ref MONITORINFO i);
    [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW")] public static extern IntPtr SetWindowLongPtr(IntPtr h, int i, IntPtr v);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    // Visible, titled, unowned top-level windows of the given processes.
    public static List<IntPtr> Of(HashSet<uint> pids) {
        var found = new List<IntPtr>();
        EnumWindows((h, l) => {
            uint pid; GetWindowThreadProcessId(h, out pid);
            if (pids.Contains(pid) && IsWindowVisible(h) && GetWindowTextLengthW(h) > 0 && GetWindow(h, 4) == IntPtr.Zero) found.Add(h);
            return true;
        }, IntPtr.Zero);
        return found;
    }
    public static void Borderless(IntPtr h) {
        var mi = new MONITORINFO(); mi.cbSize = Marshal.SizeOf(mi);
        GetMonitorInfo(MonitorFromWindow(h, 2), ref mi);
        SetWindowLongPtr(h, -16, (IntPtr)0x10000000L);   // GWL_STYLE = WS_VISIBLE only
        SetWindowPos(h, IntPtr.Zero, mi.rcMonitor.Left, mi.rcMonitor.Top, mi.rcMonitor.Right - mi.rcMonitor.Left,
            mi.rcMonitor.Bottom - mi.rcMonitor.Top, 0x0020 | 0x0040);   // FRAMECHANGED | SHOWWINDOW
    }
}
'@
[void][GameWin]::SetProcessDPIAware()
$done = New-Object 'System.Collections.Generic.HashSet[long]'
$seen = $false; $gone = 0
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    $pids = New-Object 'System.Collections.Generic.HashSet[uint32]'
    foreach ($p in @(Get-Process -Name $Names -ErrorAction SilentlyContinue)) { [void]$pids.Add([uint32]$p.Id) }
    if ($pids.Count -gt 0) { $seen = $true; $gone = 0 } elseif ($seen) { $gone++; if ($gone -ge 30) { break } }
    if ($pids.Count -gt 0) {
        foreach ($h in [GameWin]::Of($pids)) {
            if ($done.Contains([long]$h) -or [GameWin]::IsIconic($h)) { continue }
            if ($Mode -eq 'borderless') { [GameWin]::Borderless($h) } else { [void][GameWin]::ShowWindow($h, 3) }   # SW_MAXIMIZE
            [void]$done.Add([long]$h)
        }
    }
    Start-Sleep -Milliseconds 500
}
