// Adapted from SakiRinn/LiveCaptions-Translator (src/apis/WindowsAPI.cs),
// Copyright 2024 SakiRinn and other contributors, licensed under Apache-2.0.
// Modified for ChineseASR: 64-bit safe WindowLongPtr, WS_EX_NOACTIVATE,
// RegisterHotKey/UnregisterHotKey (Ctrl+Shift+L), and per-monitor HiDPI work area enumeration.

using System.Runtime.InteropServices;
using ChineseASR.CaptionOverlay.Models;

namespace ChineseASR.CaptionOverlay.Native;

public static class Win32Api
{
    public const int GWL_EXSTYLE = -20;

    public const long WS_EX_TRANSPARENT = 0x00000020L;
    public const long WS_EX_TOOLWINDOW = 0x00000080L;
    public const long WS_EX_NOACTIVATE = 0x08000000L;

    public const int WM_HOTKEY = 0x0312;

    public const uint MOD_CONTROL = 0x0002;
    public const uint MOD_SHIFT = 0x0004;
    public const uint MOD_NOREPEAT = 0x4000;
    public const uint VK_L = 0x4C;
    public const int HOTKEY_ID_UNLOCK_CLICKTHROUGH = 0x4341;

    private const uint MONITORINFOF_PRIMARY = 0x00000001;
    private const int MDT_EFFECTIVE_DPI = 0;
    private const uint SWP_NOSIZE = 0x0001;
    private const uint SWP_NOMOVE = 0x0002;
    private const uint SWP_NOZORDER = 0x0004;
    private const uint SWP_NOACTIVATE = 0x0010;
    private const uint SWP_FRAMECHANGED = 0x0020;

    [DllImport("user32.dll", EntryPoint = "GetWindowLongPtrW", SetLastError = true)]
    private static extern nint GetWindowLongPtr64(nint hWnd, int nIndex);

    [DllImport("user32.dll", EntryPoint = "GetWindowLongW", SetLastError = true)]
    private static extern int GetWindowLong32(nint hWnd, int nIndex);

    [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW", SetLastError = true)]
    private static extern nint SetWindowLongPtr64(nint hWnd, int nIndex, nint dwNewLong);

    [DllImport("user32.dll", EntryPoint = "SetWindowLongW", SetLastError = true)]
    private static extern int SetWindowLong32(nint hWnd, int nIndex, int dwNewLong);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool SetWindowPos(
        nint hWnd,
        nint hWndInsertAfter,
        int X,
        int Y,
        int cx,
        int cy,
        uint uFlags);

    public static long GetWindowExStyle(nint hWnd)
    {
        return nint.Size == 8
            ? GetWindowLongPtr64(hWnd, GWL_EXSTYLE).ToInt64()
            : GetWindowLong32(hWnd, GWL_EXSTYLE);
    }

    public static void SetWindowExStyle(nint hWnd, long exStyle)
    {
        if (nint.Size == 8)
        {
            SetWindowLongPtr64(hWnd, GWL_EXSTYLE, new nint(exStyle));
        }
        else
        {
            SetWindowLong32(hWnd, GWL_EXSTYLE, unchecked((int)exStyle));
        }

        // Flush cached extended window styles (WS_EX_NOACTIVATE / WS_EX_TRANSPARENT).
        SetWindowPos(
            hWnd,
            nint.Zero,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
    }

    public static void AddWindowExStyle(nint hWnd, long flags)
    {
        SetWindowExStyle(hWnd, GetWindowExStyle(hWnd) | flags);
    }

    public static void RemoveWindowExStyle(nint hWnd, long flags)
    {
        SetWindowExStyle(hWnd, GetWindowExStyle(hWnd) & ~flags);
    }

    [DllImport("user32.dll", SetLastError = true)]
    public static extern bool RegisterHotKey(nint hWnd, int id, uint fsModifiers, uint vk);

    [DllImport("user32.dll", SetLastError = true)]
    public static extern bool UnregisterHotKey(nint hWnd, int id);

    private delegate bool MonitorEnumProc(nint hMonitor, nint hdcMonitor, ref RECT lprcMonitor, nint dwData);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool EnumDisplayMonitors(nint hdc, nint lprcClip, MonitorEnumProc lpfnEnum, nint dwData);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetMonitorInfo(nint hMonitor, ref MONITORINFO lpmi);

    [DllImport("shcore.dll")]
    private static extern int GetDpiForMonitor(nint hMonitor, int dpiType, out uint dpiX, out uint dpiY);

    public static IReadOnlyList<MonitorWorkArea> GetMonitorWorkAreas()
    {
        var rawMonitors = new List<(RECT Work, bool IsPrimary, double Scale)>();
        EnumDisplayMonitors(nint.Zero, nint.Zero, (nint hMon, nint _, ref RECT _, nint _) =>
        {
            var info = new MONITORINFO { cbSize = (uint)Marshal.SizeOf<MONITORINFO>() };
            if (GetMonitorInfo(hMon, ref info))
            {
                double scale = 1.0;
                try
                {
                    if (GetDpiForMonitor(hMon, MDT_EFFECTIVE_DPI, out uint dpiX, out _) == 0 && dpiX >= 48)
                    {
                        scale = dpiX / 96.0;
                    }
                }
                catch
                {
                    scale = 1.0;
                }

                bool isPrimary = (info.dwFlags & MONITORINFOF_PRIMARY) != 0;
                rawMonitors.Add((info.rcWork, isPrimary, scale));
            }

            return true;
        }, nint.Zero);

        if (rawMonitors.Count == 0)
        {
            var wa = System.Windows.SystemParameters.WorkArea;
            return new[] { new MonitorWorkArea(wa.Left, wa.Top, wa.Width, wa.Height, IsPrimary: true, DpiScale: 1.0) };
        }

        double primaryScale = rawMonitors.FirstOrDefault(m => m.IsPrimary).Scale;
        if (primaryScale <= 0.5)
        {
            primaryScale = 1.0;
        }

        var result = new List<MonitorWorkArea>(rawMonitors.Count);
        foreach (var (work, isPrimary, _) in rawMonitors)
        {
            if (isPrimary)
            {
                var wa = System.Windows.SystemParameters.WorkArea;
                if (wa.Width > 0 && wa.Height > 0)
                {
                    result.Add(new MonitorWorkArea(wa.Left, wa.Top, wa.Width, wa.Height, IsPrimary: true, DpiScale: primaryScale));
                    continue;
                }
            }

            result.Add(new MonitorWorkArea(
                Left: work.Left / primaryScale,
                Top: work.Top / primaryScale,
                Width: (work.Right - work.Left) / primaryScale,
                Height: (work.Bottom - work.Top) / primaryScale,
                IsPrimary: isPrimary,
                DpiScale: primaryScale));
        }

        return result;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MONITORINFO
    {
        public uint cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }
}
