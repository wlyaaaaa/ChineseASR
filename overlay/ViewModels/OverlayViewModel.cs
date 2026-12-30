using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using ChineseASR.CaptionOverlay.Models;

namespace ChineseASR.CaptionOverlay.ViewModels;

public sealed class OverlayViewModel : INotifyPropertyChanged
{
    private static readonly Color AccentGreenColor = Color.FromRgb(0x00, 0xA6, 0x50);
    private static readonly Color PausedDotColor = Color.FromRgb(0x8C, 0x95, 0xA3);

    private CaptionThemePreset _themePreset = CaptionThemePreset.Light;
    private int _opacityPercent = 85;
    private bool _strokeEnabled;
    private int _fontSize = 24;
    private int _defaultFontSize = 24;
    private bool _topmost = true;
    private bool _isRunning = true;
    private bool _isHovered;
    private bool _isSettingsOpen;
    private bool _isClickThrough;
    private string _statusText = "等待电脑播放声音…";
    private string _skipNotice = string.Empty;
    private string _draftText = string.Empty;
    private string _copyNotice = string.Empty;
    private string _zoomNotice = string.Empty;
    private string _toastMessage = string.Empty;
    private int? _replayingId;
    private int _replaySeconds;

    public OverlayViewModel()
    {
        RefreshThemeBrushes();
    }

    public ObservableCollection<CaptionLineViewModel> Lines { get; } = new();

    public Brush AccentBrush { get; } = Freeze(new SolidColorBrush(AccentGreenColor));

    public Brush StatusDotBrush => _isRunning ? AccentBrush : Freeze(new SolidColorBrush(PausedDotColor));

    public CaptionThemePreset ThemePreset
    {
        get => _themePreset;
        private set
        {
            if (SetField(ref _themePreset, value))
            {
                OnPropertyChanged(nameof(IsDarkTheme));
                OnPropertyChanged(nameof(IsLightTheme));
                OnPropertyChanged(nameof(IsCinemaTheme));
            }
        }
    }

    public bool IsDarkTheme => _themePreset == CaptionThemePreset.Dark;
    public bool IsLightTheme => _themePreset == CaptionThemePreset.Light;
    public bool IsCinemaTheme => _themePreset == CaptionThemePreset.Cinema;

    public int OpacityPercent
    {
        get => _opacityPercent;
        set
        {
            int clamped = CaptionSettings.ClampOpacity(value);
            if (SetField(ref _opacityPercent, clamped))
            {
                OnPropertyChanged(nameof(OpacityLabel));
                RefreshThemeBrushes();
            }
        }
    }

    public string OpacityLabel => $"{OpacityPercent}%";

    public bool StrokeEnabled
    {
        get => _strokeEnabled;
        set
        {
            if (SetField(ref _strokeEnabled, value))
            {
                OnPropertyChanged(nameof(EffectiveStrokeThickness));
                OnPropertyChanged(nameof(DraftStrokeThickness));
            }
        }
    }

    public int FontSize
    {
        get => _fontSize;
        set
        {
            int clamped = CaptionSettings.ClampFontSize(value);
            if (SetField(ref _fontSize, clamped))
            {
                OnPropertyChanged(nameof(CaptionLineHeight));
                OnPropertyChanged(nameof(EffectiveStrokeThickness));
                OnPropertyChanged(nameof(DraftStrokeThickness));
            }
        }
    }

    public int DefaultFontSize
    {
        get => _defaultFontSize;
        set => _defaultFontSize = CaptionSettings.ClampFontSize(value);
    }

    public double CaptionLineHeight => Math.Round(FontSize * 1.42);

    public double EffectiveStrokeThickness => !StrokeEnabled
        ? 0.0
        : ThemePreset == CaptionThemePreset.Cinema
            ? Math.Clamp(FontSize * 0.145, 2.8, 5.2)
            : Math.Clamp(FontSize * 0.12, 2.2, 4.4);

    public double DraftStrokeThickness => !StrokeEnabled
        ? 0.0
        : Math.Max(2.0, EffectiveStrokeThickness * 0.92);

    public bool Topmost
    {
        get => _topmost;
        set
        {
            if (SetField(ref _topmost, value))
            {
                OnPropertyChanged(nameof(PinToolTip));
            }
        }
    }

    public string PinToolTip => Topmost ? "取消置顶" : "窗口置顶";

    public bool IsRunning
    {
        get => _isRunning;
        set
        {
            if (SetField(ref _isRunning, value))
            {
                OnPropertyChanged(nameof(StatusDotBrush));
                OnPropertyChanged(nameof(PauseToolTip));
                OnPropertyChanged(nameof(ShowStatusLine));
            }
        }
    }

    public string PauseToolTip => IsRunning ? "暂停字幕" : "继续字幕";

    public bool IsHovered
    {
        get => _isHovered;
        set
        {
            if (SetField(ref _isHovered, value))
            {
                OnPropertyChanged(nameof(IsToolbarVisible));
                OnPropertyChanged(nameof(ToolbarOpacity));
                OnPropertyChanged(nameof(HasFloatingToast));
                OnPropertyChanged(nameof(FloatingToastText));
            }
        }
    }

    public bool IsSettingsOpen
    {
        get => _isSettingsOpen;
        set
        {
            if (SetField(ref _isSettingsOpen, value))
            {
                OnPropertyChanged(nameof(IsToolbarVisible));
                OnPropertyChanged(nameof(ToolbarOpacity));
                OnPropertyChanged(nameof(HasFloatingToast));
                OnPropertyChanged(nameof(FloatingToastText));
            }
        }
    }

    public bool IsClickThrough
    {
        get => _isClickThrough;
        set
        {
            if (SetField(ref _isClickThrough, value))
            {
                if (value)
                {
                    _isHovered = false;
                    _isSettingsOpen = false;
                    OnPropertyChanged(nameof(IsHovered));
                    OnPropertyChanged(nameof(IsSettingsOpen));
                }

                OnPropertyChanged(nameof(IsToolbarVisible));
                OnPropertyChanged(nameof(ToolbarOpacity));
                OnPropertyChanged(nameof(HasFloatingToast));
                OnPropertyChanged(nameof(FloatingToastText));
            }
        }
    }

    public bool IsToolbarVisible => (IsHovered || IsSettingsOpen) && !IsClickThrough;
    public double ToolbarOpacity => IsToolbarVisible ? 1.0 : 0.0;

    public string StatusText
    {
        get => _statusText;
        set
        {
            if (SetField(ref _statusText, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(ShowStatusLine));
                OnPropertyChanged(nameof(ToolbarTitleText));
            }
        }
    }

    public string SkipNotice
    {
        get => _skipNotice;
        set
        {
            if (SetField(ref _skipNotice, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(ToolbarTitleText));
                OnPropertyChanged(nameof(HasFloatingToast));
                OnPropertyChanged(nameof(FloatingToastText));
            }
        }
    }

    public string DraftText
    {
        get => _draftText;
        set
        {
            if (SetField(ref _draftText, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(HasDraft));
                OnPropertyChanged(nameof(ShowStatusLine));
            }
        }
    }

    public bool HasDraft => !string.IsNullOrWhiteSpace(DraftText);

    public bool ShowStatusLine =>
        !HasDraft
        && !string.IsNullOrWhiteSpace(StatusText)
        && (Lines.Count == 0 || IsRunning || StatusText == "已暂停");

    public string CopyNotice
    {
        get => _copyNotice;
        set
        {
            if (SetField(ref _copyNotice, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(CopyButtonLabel));
            }
        }
    }

    public string CopyButtonLabel => string.IsNullOrWhiteSpace(CopyNotice) ? "复制近 3 分钟" : CopyNotice;

    public string ZoomNotice
    {
        get => _zoomNotice;
        set
        {
            if (SetField(ref _zoomNotice, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(ToolbarTitleText));
            }
        }
    }

    public string ToastMessage
    {
        get => _toastMessage;
        set
        {
            if (SetField(ref _toastMessage, value ?? string.Empty))
            {
                OnPropertyChanged(nameof(HasFloatingToast));
                OnPropertyChanged(nameof(FloatingToastText));
            }
        }
    }

    public bool HasFloatingToast =>
        !string.IsNullOrWhiteSpace(ToastMessage)
        || (!IsToolbarVisible && !string.IsNullOrWhiteSpace(SkipNotice));

    public string FloatingToastText =>
        !string.IsNullOrWhiteSpace(ToastMessage) ? ToastMessage : SkipNotice;

    public string ToolbarTitleText
    {
        get
        {
            if (!string.IsNullOrWhiteSpace(ZoomNotice))
            {
                return ZoomNotice;
            }

            if (!string.IsNullOrWhiteSpace(SkipNotice))
            {
                return SkipNotice;
            }

            if (!IsRunning)
            {
                return "实时字幕 · 已暂停";
            }

            if (StatusText == "系统已静音")
            {
                return "系统已静音";
            }

            return "实时字幕";
        }
    }

    public int? ReplayingId => _replayingId;
    public int ReplaySeconds => _replaySeconds;

    // Theme-aware brushes (never affected by window opacity; text always stays 100% opaque).
    public Brush CardBackgroundBrush { get; private set; } = Brushes.Transparent;
    public Brush CardBorderBrush { get; private set; } = Brushes.Transparent;
    public Brush ToolbarBackgroundBrush { get; private set; } = Brushes.Transparent;
    public Brush ToolbarBorderBrush { get; private set; } = Brushes.Transparent;
    public Brush ControlForegroundBrush { get; private set; } = Brushes.White;
    public Brush ControlMutedBrush { get; private set; } = Brushes.Gray;
    public Brush ControlHoverBrush { get; private set; } = Brushes.Transparent;
    public Brush SegmentTrackBrush { get; private set; } = Brushes.Transparent;
    public Brush SegmentActiveBrush { get; private set; } = Brushes.Transparent;
    public Brush PrimaryTextBrush { get; private set; } = Brushes.White;
    public Brush SecondaryTextBrush { get; private set; } = Brushes.LightGray;
    public Brush DraftTextBrush { get; private set; } = Brushes.White;
    public Brush StatusTextBrush { get; private set; } = Brushes.LightGray;
    public Brush StrokeBrush { get; private set; } = Brushes.Black;
    public Brush ReplayRowBackgroundBrush { get; private set; } = Brushes.Transparent;
    public Brush ReplayRowBorderBrush { get; private set; } = Brushes.Transparent;
    public Brush RowHoverBrush { get; private set; } = Brushes.Transparent;
    public Brush PopoverBackgroundBrush { get; private set; } = Brushes.Black;
    public Brush PopoverBorderBrush { get; private set; } = Brushes.Gray;
    public Brush ScrollThumbBrush { get; private set; } = Brushes.Gray;
    public Brush ToastBackgroundBrush { get; private set; } = Brushes.Black;
    public Brush ToastForegroundBrush { get; private set; } = Brushes.White;
    public Brush ResizeGripBrush { get; private set; } = Brushes.Transparent;
    public FontWeight CaptionFontWeight => IsCinemaTheme ? FontWeights.SemiBold : FontWeights.Medium;

    public void ApplySettings(CaptionSettings settings, int defaultFontSize)
    {
        DefaultFontSize = defaultFontSize;
        ThemePreset = CaptionSettings.ParseTheme(settings.Theme);
        OpacityPercent = CaptionSettings.ClampOpacity(settings.OpacityPercent);
        StrokeEnabled = settings.StrokeEnabled;
        FontSize = settings.FontSize.HasValue
            ? CaptionSettings.ClampFontSize(settings.FontSize.Value)
            : DefaultFontSize;
        Topmost = settings.Topmost;
        RefreshThemeBrushes();
    }

    public CaptionSettings ExportSettings(ResolvedPlacement currentBounds, ResolvedPlacement defaultBounds)
    {
        var settings = new CaptionSettings
        {
            Version = CaptionSettings.CurrentVersion,
            Theme = CaptionSettings.ThemeToKey(ThemePreset),
            OpacityPercent = OpacityPercent,
            StrokeEnabled = StrokeEnabled,
            Topmost = Topmost,
        };

        if (!WindowPlacementCalculator.IsCloseToDefault(currentBounds, defaultBounds))
        {
            settings.X = Math.Round(currentBounds.Left);
            settings.Y = Math.Round(currentBounds.Top);
            settings.W = Math.Round(currentBounds.Width);
            settings.H = Math.Round(currentBounds.Height);
        }

        if (FontSize != DefaultFontSize)
        {
            settings.FontSize = FontSize;
        }

        return settings;
    }

    public void SelectTheme(CaptionThemePreset preset)
    {
        var defaults = CaptionSettings.Themes[preset];
        ThemePreset = preset;
        _opacityPercent = defaults.DefaultOpacityPercent;
        _strokeEnabled = defaults.DefaultStrokeEnabled;
        OnPropertyChanged(nameof(OpacityPercent));
        OnPropertyChanged(nameof(OpacityLabel));
        OnPropertyChanged(nameof(StrokeEnabled));
        OnPropertyChanged(nameof(EffectiveStrokeThickness));
        OnPropertyChanged(nameof(DraftStrokeThickness));
        OnPropertyChanged(nameof(CaptionFontWeight));
        RefreshThemeBrushes();
    }

    public void AdjustOpacity(int deltaPercent)
    {
        OpacityPercent = CaptionSettings.ClampOpacity(OpacityPercent + deltaPercent);
    }

    public bool AdjustFontSize(int delta)
    {
        int next = CaptionSettings.ClampFontSize(FontSize + delta);
        if (next == FontSize)
        {
            ZoomNotice = $"字号 {FontSize} px";
            return false;
        }

        FontSize = next;
        ZoomNotice = $"字号 {FontSize} px";
        return true;
    }

    public void ResetFontSize()
    {
        FontSize = DefaultFontSize;
        ZoomNotice = $"字号 {FontSize} px";
    }

    public static Key ResolveKey(Key key, Key imeProcessedKey) =>
        key == Key.ImeProcessed ? imeProcessedKey : key;

    /// <summary>
    /// Handles Ctrl+- / Ctrl+= / Ctrl++ / Ctrl+0 for BOTH main keyboard and numpad,
    /// including when Chinese IME wraps the key as Key.ImeProcessed.
    /// </summary>
    public bool HandleZoomKey(Key key, ModifierKeys modifiers, Key imeProcessedKey = Key.None)
    {
        if ((modifiers & ModifierKeys.Control) == 0 || (modifiers & ModifierKeys.Alt) != 0)
        {
            return false;
        }

        switch (ResolveKey(key, imeProcessedKey))
        {
            case Key.OemMinus:
            case Key.Subtract:
                AdjustFontSize(-CaptionSettings.FontStep);
                return true;

            case Key.OemPlus:
            case Key.Add:
                AdjustFontSize(CaptionSettings.FontStep);
                return true;

            case Key.D0:
            case Key.NumPad0:
                ResetFontSize();
                return true;

            default:
                return false;
        }
    }

    public bool ApplyServerMessage(ServerMessage message)
    {
        if (message == null || string.IsNullOrWhiteSpace(message.Type))
        {
            return false;
        }

        switch (message.Type)
        {
            case "state":
                return ApplyStateMessage(message);

            case "copy_result":
                CopyNotice = string.IsNullOrWhiteSpace(message.Notice) ? "已复制" : message.Notice!;
                return false;

            default:
                return false;
        }
    }

    private bool ApplyStateMessage(ServerMessage message)
    {
        bool itemsOrDraftChanged = false;

        if (message.Running.HasValue)
        {
            IsRunning = message.Running.Value;
        }

        if (message.Status != null)
        {
            StatusText = message.Status;
        }

        if (message.SkipNotice != null)
        {
            SkipNotice = message.SkipNotice;
        }

        if (message.Draft != null)
        {
            if (DraftText != message.Draft)
            {
                DraftText = message.Draft;
                itemsOrDraftChanged = true;
            }
        }

        _replayingId = message.ReplayingId;
        _replaySeconds = message.ReplaySec ?? 0;

        if (message.Items != null)
        {
            var incoming = message.Items;
            var incomingIds = new HashSet<int>(incoming.Select(x => x.Id));

            // Remove expired lines in place.
            for (int i = Lines.Count - 1; i >= 0; i--)
            {
                if (!incomingIds.Contains(Lines[i].Id))
                {
                    Lines.RemoveAt(i);
                    itemsOrDraftChanged = true;
                }
            }

            // Update existing or append new lines in place (prevents layout jitter).
            int total = incoming.Count;
            for (int i = 0; i < total; i++)
            {
                var dto = incoming[i];
                bool isReplaying = _replayingId.HasValue && _replayingId.Value == dto.Id;
                bool isDimmed = !isReplaying && i < total - 2;

                if (i < Lines.Count && Lines[i].Id == dto.Id)
                {
                    var line = Lines[i];
                    if (line.Text != dto.Text)
                    {
                        line.Text = dto.Text;
                        itemsOrDraftChanged = true;
                    }

                    line.IsReplayable = dto.Replayable;
                    line.IsReplaying = isReplaying;
                    line.ReplaySeconds = isReplaying ? _replaySeconds : 0;
                    line.IsDimmed = isDimmed;
                }
                else
                {
                    var existingIdx = IndexOfLine(dto.Id);
                    if (existingIdx >= 0)
                    {
                        Lines.Move(existingIdx, i);
                        var line = Lines[i];
                        line.Text = dto.Text;
                        line.IsReplayable = dto.Replayable;
                        line.IsReplaying = isReplaying;
                        line.ReplaySeconds = isReplaying ? _replaySeconds : 0;
                        line.IsDimmed = isDimmed;
                    }
                    else
                    {
                        var added = new CaptionLineViewModel(dto.Id, dto.Text, dto.Replayable)
                        {
                            IsReplaying = isReplaying,
                            ReplaySeconds = isReplaying ? _replaySeconds : 0,
                            IsDimmed = isDimmed,
                        };
                        Lines.Insert(i, added);
                    }

                    itemsOrDraftChanged = true;
                }
            }

            OnPropertyChanged(nameof(ShowStatusLine));
        }

        OnPropertyChanged(nameof(ReplayingId));
        OnPropertyChanged(nameof(ReplaySeconds));
        return itemsOrDraftChanged;
    }

    private int IndexOfLine(int id)
    {
        for (int i = 0; i < Lines.Count; i++)
        {
            if (Lines[i].Id == id)
            {
                return i;
            }
        }

        return -1;
    }

    public object CreateDebugSnapshot() => new
    {
        theme = CaptionSettings.ThemeToKey(ThemePreset),
        opacity = OpacityPercent,
        stroke = StrokeEnabled,
        font_size = FontSize,
        running = IsRunning,
        topmost = Topmost,
        click_through = IsClickThrough,
        status = StatusText,
        skip_notice = SkipNotice,
        draft = DraftText,
        copy_notice = CopyNotice,
        replaying_id = ReplayingId,
        replay_sec = ReplaySeconds,
        items = Lines.Select(l => new
        {
            id = l.Id,
            text = l.Text,
            replayable = l.IsReplayable,
            replaying = l.IsReplaying,
        }).ToArray(),
    };

    private void RefreshThemeBrushes()
    {
        double ratio = OpacityPercent / 100.0;
        byte bgAlpha = (byte)Math.Round(ratio * 255.0);

        if (ThemePreset == CaptionThemePreset.Light)
        {
            byte borderAlpha = (byte)Math.Round(ratio * 38.0);
            CardBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(bgAlpha, 0xFA, 0xF9, 0xF5)));
            CardBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(borderAlpha, 0x14, 0x18, 0x1F)));
            ToolbarBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xF0, 0xFF, 0xFF, 0xFF)));
            ToolbarBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x22, 0x14, 0x18, 0x1F)));
            ControlForegroundBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x1B, 0x22, 0x2C)));
            ControlMutedBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x64, 0x70, 0x82)));
            ControlHoverBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x12, 0x14, 0x18, 0x1F)));
            SegmentTrackBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x0E, 0x14, 0x18, 0x1F)));
            SegmentActiveBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xFF, 0xFF, 0xFF)));
            PrimaryTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x14, 0x18, 0x1F)));
            SecondaryTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x5A, 0x64, 0x73)));
            DraftTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x23, 0x2B, 0x36)));
            StatusTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x64, 0x70, 0x82)));
            StrokeBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xEB, 0xFF, 0xFF, 0xFF)));
            ReplayRowBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x24, 0x00, 0xA6, 0x50)));
            ReplayRowBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x6E, 0x00, 0xA6, 0x50)));
            RowHoverBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x0D, 0x14, 0x18, 0x1F)));
            PopoverBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xFC, 0xFA, 0xF9, 0xF5)));
            PopoverBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x26, 0x14, 0x18, 0x1F)));
            ScrollThumbBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x45, 0x14, 0x18, 0x1F)));
            ToastBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xF2, 0xFF, 0xFF, 0xFF)));
            ToastForegroundBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x14, 0x18, 0x1F)));
            ResizeGripBrush = Freeze(new SolidColorBrush(Color.FromArgb((byte)Math.Round(ratio * 72.0), 0x14, 0x18, 0x1F)));
        }
        else
        {
            // Dark (#14181F) and Cinema (0% opacity #14181F + crisp white text with black vector outline)
            byte borderAlpha = (byte)Math.Round(ratio * 42.0);
            CardBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(bgAlpha, 0x14, 0x18, 0x1F)));
            CardBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(borderAlpha, 0xFF, 0xFF, 0xFF)));
            ToolbarBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xDE, 0x1A, 0x20, 0x2B)));
            ToolbarBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x28, 0xFF, 0xFF, 0xFF)));
            ControlForegroundBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xEC, 0xF1, 0xF8)));
            ControlMutedBrush = Freeze(new SolidColorBrush(Color.FromRgb(0x9C, 0xA8, 0xBA)));
            ControlHoverBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x20, 0xFF, 0xFF, 0xFF)));
            SegmentTrackBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x18, 0xFF, 0xFF, 0xFF)));
            SegmentActiveBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x2E, 0xFF, 0xFF, 0xFF)));
            PrimaryTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xFF, 0xFF, 0xFF)));
            SecondaryTextBrush = Freeze(new SolidColorBrush(
                ThemePreset == CaptionThemePreset.Cinema
                    ? Color.FromRgb(0xEC, 0xF0, 0xF7)
                    : Color.FromRgb(0xC2, 0xCB, 0xD8)));
            DraftTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xF0, 0xF6, 0xFF)));
            StatusTextBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xAE, 0xB8, 0xC8)));
            StrokeBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xF5, 0x00, 0x00, 0x00)));
            byte replayBgAlpha = OpacityPercent < 15 ? (byte)0x54 : (byte)0x32;
            ReplayRowBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(replayBgAlpha, 0x00, 0xA6, 0x50)));
            ReplayRowBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x99, 0x00, 0xA6, 0x50)));
            RowHoverBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x18, 0xFF, 0xFF, 0xFF)));
            PopoverBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xF4, 0x18, 0x1E, 0x28)));
            PopoverBorderBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x30, 0xFF, 0xFF, 0xFF)));
            ScrollThumbBrush = Freeze(new SolidColorBrush(Color.FromArgb(0x4D, 0xFF, 0xFF, 0xFF)));
            ToastBackgroundBrush = Freeze(new SolidColorBrush(Color.FromArgb(0xE8, 0x16, 0x1C, 0x25)));
            ToastForegroundBrush = Freeze(new SolidColorBrush(Color.FromRgb(0xF4, 0xF7, 0xFC)));
            ResizeGripBrush = Freeze(new SolidColorBrush(Color.FromArgb((byte)Math.Round(ratio * 90.0), 0xFF, 0xFF, 0xFF)));
        }

        OnPropertyChanged(nameof(CardBackgroundBrush));
        OnPropertyChanged(nameof(CardBorderBrush));
        OnPropertyChanged(nameof(ToolbarBackgroundBrush));
        OnPropertyChanged(nameof(ToolbarBorderBrush));
        OnPropertyChanged(nameof(ControlForegroundBrush));
        OnPropertyChanged(nameof(ControlMutedBrush));
        OnPropertyChanged(nameof(ControlHoverBrush));
        OnPropertyChanged(nameof(SegmentTrackBrush));
        OnPropertyChanged(nameof(SegmentActiveBrush));
        OnPropertyChanged(nameof(PrimaryTextBrush));
        OnPropertyChanged(nameof(SecondaryTextBrush));
        OnPropertyChanged(nameof(DraftTextBrush));
        OnPropertyChanged(nameof(StatusTextBrush));
        OnPropertyChanged(nameof(StrokeBrush));
        OnPropertyChanged(nameof(ReplayRowBackgroundBrush));
        OnPropertyChanged(nameof(ReplayRowBorderBrush));
        OnPropertyChanged(nameof(RowHoverBrush));
        OnPropertyChanged(nameof(PopoverBackgroundBrush));
        OnPropertyChanged(nameof(PopoverBorderBrush));
        OnPropertyChanged(nameof(ScrollThumbBrush));
        OnPropertyChanged(nameof(ToastBackgroundBrush));
        OnPropertyChanged(nameof(ToastForegroundBrush));
        OnPropertyChanged(nameof(ResizeGripBrush));
        OnPropertyChanged(nameof(CaptionFontWeight));
    }

    private static SolidColorBrush Freeze(SolidColorBrush brush)
    {
        if (brush.CanFreeze)
        {
            brush.Freeze();
        }

        return brush;
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    private bool SetField<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
        {
            return false;
        }

        field = value;
        OnPropertyChanged(name);
        return true;
    }

    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
