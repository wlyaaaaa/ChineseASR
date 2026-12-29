// Adapted from SakiRinn/LiveCaptions-Translator (src/windows/OverlayWindow.xaml.cs),
// Copyright 2024 SakiRinn and other contributors, licensed under Apache-2.0.
// Modified for ChineseASR: JSONL stdin/stdout bridge, WS_EX_NOACTIVATE launch,
// Ctrl+Shift+L click-through unlock via RegisterHotKey, HiDPI v3 caption.json persistence.

using System.Windows;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Threading;
using ChineseASR.CaptionOverlay.Models;
using ChineseASR.CaptionOverlay.Native;
using ChineseASR.CaptionOverlay.Services;
using ChineseASR.CaptionOverlay.ViewModels;

namespace ChineseASR.CaptionOverlay.Views;

public partial class OverlayWindow : Window
{
    private readonly string _prefsPath;
    private readonly OverlayViewModel _vm = new();
    private readonly JsonlProtocolHost _protocol = new();
    private readonly DispatcherTimer _zoomNoticeTimer;
    private readonly DispatcherTimer _copyNoticeTimer;
    private readonly DispatcherTimer _toastTimer;
    private readonly DispatcherTimer _saveDebounceTimer;

    private ResolvedPlacement _defaultPlacement;
    private HwndSource? _hwndSource;
    private bool _hotkeyRegistered;
    private bool _closingFromServer;
    private bool _closedNotified;

    public OverlayWindow(string prefsPath)
    {
        _prefsPath = prefsPath;
        InitializeComponent();
        DataContext = _vm;

        var monitors = Win32Api.GetMonitorWorkAreas();
        var primary = monitors.FirstOrDefault(m => m.IsPrimary) ?? monitors[0];
        _defaultPlacement = WindowPlacementCalculator.ComputeDefault(primary);

        var loaded = CaptionSettings.LoadFromFile(_prefsPath);
        var resolved = WindowPlacementCalculator.Resolve(loaded, monitors);

        _vm.ApplySettings(loaded, _defaultPlacement.FontSize);
        _vm.FontSize = resolved.FontSize;

        Left = resolved.Left;
        Top = resolved.Top;
        Width = resolved.Width;
        Height = resolved.Height;

        _zoomNoticeTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(1200) };
        _zoomNoticeTimer.Tick += (_, _) =>
        {
            _zoomNoticeTimer.Stop();
            _vm.ZoomNotice = string.Empty;
        };

        _copyNoticeTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(1400) };
        _copyNoticeTimer.Tick += (_, _) =>
        {
            _copyNoticeTimer.Stop();
            _vm.CopyNotice = string.Empty;
        };

        _toastTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(3200) };
        _toastTimer.Tick += (_, _) =>
        {
            _toastTimer.Stop();
            _vm.ToastMessage = string.Empty;
        };

        _saveDebounceTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(400) };
        _saveDebounceTimer.Tick += (_, _) =>
        {
            _saveDebounceTimer.Stop();
            SaveSettings();
        };

        RootView.DragMoveRequested += OnDragMoveRequested;
        RootView.PauseResumeRequested += () => _protocol.SendCommand(_vm.IsRunning ? "pause" : "resume");
        RootView.CopyThreeMinRequested += () => _protocol.SendCommand("copy_3min");
        RootView.CloseRequested += RequestClose;
        RootView.ClickThroughRequested += EnableClickThrough;
        RootView.ReplayLineRequested += id => _protocol.SendCommand("replay", id: id);
        RootView.StopReplayRequested += () => _protocol.SendCommand("stop_replay");
        RootView.ZoomFeedbackRequested += RestartZoomNoticeTimer;
        RootView.SettingsChanged += ScheduleSave;

        SourceInitialized += OnSourceInitialized;
        ContentRendered += OnContentRendered;
        Closed += OnWindowClosed;

        _protocol.MessageReceived += msg => Dispatcher.BeginInvoke(() => HandleServerMessage(msg));
        _protocol.EndOfStream += () => Dispatcher.BeginInvoke(() =>
        {
            _closingFromServer = true;
            Close();
        });
    }

    private void OnSourceInitialized(object? sender, EventArgs e)
    {
        var hwnd = new WindowInteropHelper(this).Handle;
        // Prevent stealing foreground focus from video/game/editor on initial show.
        Win32Api.AddWindowExStyle(hwnd, Win32Api.WS_EX_NOACTIVATE | Win32Api.WS_EX_TOOLWINDOW);

        _hwndSource = HwndSource.FromHwnd(hwnd);
        _hwndSource?.AddHook(WndProc);
    }

    private void OnContentRendered(object? sender, EventArgs e)
    {
        var hwnd = new WindowInteropHelper(this).Handle;
        // Allow intentional click focus once shown, while staying out of Alt+Tab.
        Win32Api.RemoveWindowExStyle(hwnd, Win32Api.WS_EX_NOACTIVATE);

        _protocol.Start();
        _protocol.SendCommand("ready");
    }

    private nint WndProc(nint hwnd, int msg, nint wParam, nint lParam, ref bool handled)
    {
        if (msg == Win32Api.WM_HOTKEY && wParam.ToInt32() == Win32Api.HOTKEY_ID_UNLOCK_CLICKTHROUGH)
        {
            DisableClickThrough();
            handled = true;
        }

        return nint.Zero;
    }

    private void HandleServerMessage(ServerMessage msg)
    {
        if (string.Equals(msg.Type, "quit", StringComparison.OrdinalIgnoreCase))
        {
            _closingFromServer = true;
            Close();
            return;
        }

        if (string.Equals(msg.Type, "copy_result", StringComparison.OrdinalIgnoreCase))
        {
            string notice = msg.Notice ?? "暂无字幕";
            if (!string.IsNullOrEmpty(msg.Text))
            {
                if (!TrySetClipboardText(msg.Text))
                {
                    notice = "复制失败";
                }
            }

            _vm.CopyNotice = notice;
            _copyNoticeTimer.Stop();
            _copyNoticeTimer.Start();
            return;
        }

        bool changed = _vm.ApplyServerMessage(msg);
        if (changed)
        {
            Dispatcher.BeginInvoke(RootView.ScrollToBottomIfFollowing, DispatcherPriority.Background);
        }
    }

    private static bool TrySetClipboardText(string text)
    {
        for (int attempt = 0; attempt < 3; attempt++)
        {
            try
            {
                Clipboard.SetDataObject(text, copy: true);
                return true;
            }
            catch
            {
                Thread.Sleep(20);
            }
        }

        return false;
    }

    private void EnableClickThrough()
    {
        if (_vm.IsClickThrough)
        {
            return;
        }

        var hwnd = new WindowInteropHelper(this).Handle;
        if (hwnd == nint.Zero)
        {
            return;
        }

        bool registered = _hotkeyRegistered || Win32Api.RegisterHotKey(
            hwnd,
            Win32Api.HOTKEY_ID_UNLOCK_CLICKTHROUGH,
            Win32Api.MOD_CONTROL | Win32Api.MOD_SHIFT | Win32Api.MOD_NOREPEAT,
            Win32Api.VK_L);

        if (!registered)
        {
            // Never trap the owner in click-through mode if Ctrl+Shift+L is already taken.
            ShowToast("无法锁定穿透：Ctrl+Shift+L 已被其他程序占用");
            return;
        }

        _hotkeyRegistered = true;
        Win32Api.AddWindowExStyle(hwnd, Win32Api.WS_EX_TRANSPARENT);
        _vm.IsClickThrough = true;
        ShowToast("已锁定鼠标穿透 · 按 Ctrl+Shift+L 解锁");
    }

    private void DisableClickThrough()
    {
        var hwnd = new WindowInteropHelper(this).Handle;
        if (hwnd != nint.Zero)
        {
            Win32Api.RemoveWindowExStyle(hwnd, Win32Api.WS_EX_TRANSPARENT);
            if (_hotkeyRegistered)
            {
                Win32Api.UnregisterHotKey(hwnd, Win32Api.HOTKEY_ID_UNLOCK_CLICKTHROUGH);
                _hotkeyRegistered = false;
            }
        }

        _vm.IsClickThrough = false;
        ShowToast("已解除鼠标穿透");
    }

    private void ShowToast(string message)
    {
        _vm.ToastMessage = message;
        _toastTimer.Stop();
        if (!string.IsNullOrWhiteSpace(message))
        {
            _toastTimer.Start();
        }
    }

    private void RestartZoomNoticeTimer()
    {
        _zoomNoticeTimer.Stop();
        _zoomNoticeTimer.Start();
    }

    private void ScheduleSave()
    {
        _saveDebounceTimer.Stop();
        _saveDebounceTimer.Start();
    }

    private void SaveSettings()
    {
        try
        {
            var current = new ResolvedPlacement(Left, Top, Width, Height, _vm.FontSize);
            var settings = _vm.ExportSettings(current, _defaultPlacement);
            settings.SaveToFile(_prefsPath);
        }
        catch
        {
            // Non-fatal persistence failure.
        }
    }

    private void RequestClose()
    {
        if (!_closedNotified && !_closingFromServer)
        {
            _closedNotified = true;
            _protocol.SendCommand("close");
        }

        Close();
    }

    private void OnDragMoveRequested()
    {
        if (_vm.IsClickThrough)
        {
            return;
        }

        try
        {
            DragMove();
            ScheduleSave();
        }
        catch (InvalidOperationException)
        {
            // Mouse released before DragMove started.
        }
    }

    private void Window_MouseEnter(object sender, MouseEventArgs e)
    {
        if (!_vm.IsClickThrough)
        {
            _vm.IsHovered = true;
        }
    }

    private void Window_MouseLeave(object sender, MouseEventArgs e)
    {
        if (!_vm.IsSettingsOpen)
        {
            _vm.IsHovered = false;
        }
    }

    private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        var resolvedKey = OverlayViewModel.ResolveKey(e.Key, e.ImeProcessedKey);
        if (_vm.HandleZoomKey(resolvedKey, Keyboard.Modifiers))
        {
            RestartZoomNoticeTimer();
            ScheduleSave();
            e.Handled = true;
        }
    }

    private void Window_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if ((Keyboard.Modifiers & ModifierKeys.Control) != 0)
        {
            _vm.AdjustFontSize(e.Delta > 0 ? CaptionSettings.FontStep : -CaptionSettings.FontStep);
            RestartZoomNoticeTimer();
            ScheduleSave();
            e.Handled = true;
        }
    }

    private void TopThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        double nextHeight = Height - e.VerticalChange;
        if (nextHeight >= MinHeight)
        {
            Top += e.VerticalChange;
            Height = nextHeight;
        }
    }

    private void BottomThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        double nextHeight = Height + e.VerticalChange;
        if (nextHeight >= MinHeight)
        {
            Height = nextHeight;
        }
    }

    private void LeftThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        double nextWidth = Width - e.HorizontalChange;
        if (nextWidth >= MinWidth)
        {
            Left += e.HorizontalChange;
            Width = nextWidth;
        }
    }

    private void RightThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        double nextWidth = Width + e.HorizontalChange;
        if (nextWidth >= MinWidth)
        {
            Width = nextWidth;
        }
    }

    private void TopLeftThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        TopThumb_OnDragDelta(sender, e);
        LeftThumb_OnDragDelta(sender, e);
    }

    private void TopRightThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        TopThumb_OnDragDelta(sender, e);
        RightThumb_OnDragDelta(sender, e);
    }

    private void BottomLeftThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        BottomThumb_OnDragDelta(sender, e);
        LeftThumb_OnDragDelta(sender, e);
    }

    private void BottomRightThumb_OnDragDelta(object sender, DragDeltaEventArgs e)
    {
        BottomThumb_OnDragDelta(sender, e);
        RightThumb_OnDragDelta(sender, e);
    }

    private void ResizeThumb_DragCompleted(object sender, DragCompletedEventArgs e) => ScheduleSave();

    private void OnWindowClosed(object? sender, EventArgs e)
    {
        _zoomNoticeTimer.Stop();
        _copyNoticeTimer.Stop();
        _toastTimer.Stop();
        _saveDebounceTimer.Stop();

        var hwnd = new WindowInteropHelper(this).Handle;
        if (hwnd != nint.Zero && _hotkeyRegistered)
        {
            Win32Api.UnregisterHotKey(hwnd, Win32Api.HOTKEY_ID_UNLOCK_CLICKTHROUGH);
            _hotkeyRegistered = false;
        }

        _hwndSource?.RemoveHook(WndProc);
        SaveSettings();

        if (!_closedNotified && !_closingFromServer)
        {
            _closedNotified = true;
            _protocol.SendCommand("close");
        }

        _protocol.Dispose();
    }
}
