using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using ChineseASR.CaptionOverlay.Models;
using ChineseASR.CaptionOverlay.ViewModels;

namespace ChineseASR.CaptionOverlay.Views;

public partial class OverlayView : UserControl
{
    public const double InlineSliderMinWidth = 780.0;
    public const double TitleLabelMinWidth = 640.0;

    private bool _followBottom = true;
    private DateTime _settingsPopupClosedUtc = DateTime.MinValue;

    public OverlayView()
    {
        InitializeComponent();
        SizeChanged += OnViewSizeChanged;
    }

    public event Action? DragMoveRequested;
    public event Action? PauseResumeRequested;
    public event Action? CopyThreeMinRequested;
    public event Action? CloseRequested;
    public event Action? ClickThroughRequested;
    public event Action<int>? ReplayLineRequested;
    public event Action? StopReplayRequested;
    public event Action? ZoomFeedbackRequested;
    public event Action? SettingsChanged;

    private OverlayViewModel? ViewModel => DataContext as OverlayViewModel;

    public void ScrollToBottomIfFollowing()
    {
        if (_followBottom && ViewModel?.ReplayingId == null)
        {
            CaptionScroller.ScrollToEnd();
        }
    }

    public void UpdateResponsiveControls(double width)
    {
        InlineOpacitySlider.Visibility = width >= InlineSliderMinWidth ? Visibility.Visible : Visibility.Collapsed;
        ToolbarTitleTextBlock.Visibility = width >= TitleLabelMinWidth ? Visibility.Visible : Visibility.Collapsed;
    }

    private void OnViewSizeChanged(object sender, SizeChangedEventArgs e)
    {
        UpdateResponsiveControls(e.NewSize.Width);
        ScrollToBottomIfFollowing();
    }

    private void CaptionScroller_ScrollChanged(object sender, ScrollChangedEventArgs e)
    {
        // Only treat manual user scrolling (neither extent nor viewport height changed) as disabling follow-bottom.
        if (e.ExtentHeightChange == 0 && e.ViewportHeightChange == 0)
        {
            _followBottom = CaptionScroller.VerticalOffset >= CaptionScroller.ScrollableHeight - 6.0;
        }
        else if (_followBottom && ViewModel?.ReplayingId == null)
        {
            CaptionScroller.ScrollToEnd();
        }
    }

    private void Background_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.OriginalSource is FrameworkElement fe && fe.DataContext is CaptionLineViewModel)
        {
            return;
        }

        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMoveRequested?.Invoke();
        }
    }

    private void Toolbar_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMoveRequested?.Invoke();
            e.Handled = true;
        }
    }

    private void CaptionLine_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (sender is FrameworkElement { DataContext: CaptionLineViewModel line })
        {
            if (line.IsReplaying)
            {
                StopReplayRequested?.Invoke();
                e.Handled = true;
            }
            else if (line.IsReplayable)
            {
                ReplayLineRequested?.Invoke(line.Id);
                e.Handled = true;
            }
        }
    }

    private void StopReplayPill_Click(object sender, RoutedEventArgs e)
    {
        StopReplayRequested?.Invoke();
        e.Handled = true;
    }

    private void ThemeDark_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.SelectTheme(CaptionThemePreset.Dark);
        SettingsChanged?.Invoke();
    }

    private void ThemeLight_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.SelectTheme(CaptionThemePreset.Light);
        SettingsChanged?.Invoke();
    }

    private void ThemeCinema_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.SelectTheme(CaptionThemePreset.Cinema);
        SettingsChanged?.Invoke();
    }

    private void OpacityPopoverButton_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel == null)
        {
            return;
        }

        // Guard against Popup(StaysOpen=False) closing on MouseDown and Click re-opening on MouseUp.
        if (!ViewModel.IsSettingsOpen && (DateTime.UtcNow - _settingsPopupClosedUtc).TotalMilliseconds < 220)
        {
            return;
        }

        ViewModel.IsSettingsOpen = !ViewModel.IsSettingsOpen;
    }

    private void SettingsPopup_Closed(object? sender, EventArgs e)
    {
        _settingsPopupClosedUtc = DateTime.UtcNow;
        if (ViewModel != null)
        {
            ViewModel.IsSettingsOpen = false;
            if (!IsMouseOver)
            {
                ViewModel.IsHovered = false;
            }

            SettingsChanged?.Invoke();
        }
    }

    private void OpacitySlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (IsLoaded)
        {
            SettingsChanged?.Invoke();
        }
    }

    private void OpacityDecrease_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.AdjustOpacity(-CaptionSettings.OpacityStep);
        SettingsChanged?.Invoke();
    }

    private void OpacityIncrease_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.AdjustOpacity(CaptionSettings.OpacityStep);
        SettingsChanged?.Invoke();
    }

    private void OpacityPreset0_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.OpacityPercent = 0;
            SettingsChanged?.Invoke();
        }
    }

    private void OpacityPreset45_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.OpacityPercent = 45;
            SettingsChanged?.Invoke();
        }
    }

    private void OpacityPreset72_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.OpacityPercent = 72;
            SettingsChanged?.Invoke();
        }
    }

    private void OpacityPreset85_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.OpacityPercent = 85;
            SettingsChanged?.Invoke();
        }
    }

    private void ToggleStroke_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.StrokeEnabled = !ViewModel.StrokeEnabled;
            SettingsChanged?.Invoke();
        }
    }

    private void FontDecrease_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.AdjustFontSize(-CaptionSettings.FontStep);
        ZoomFeedbackRequested?.Invoke();
        SettingsChanged?.Invoke();
    }

    private void FontIncrease_Click(object sender, RoutedEventArgs e)
    {
        ViewModel?.AdjustFontSize(CaptionSettings.FontStep);
        ZoomFeedbackRequested?.Invoke();
        SettingsChanged?.Invoke();
    }

    private void TogglePin_Click(object sender, RoutedEventArgs e)
    {
        if (ViewModel != null)
        {
            ViewModel.Topmost = !ViewModel.Topmost;
            SettingsChanged?.Invoke();
        }
    }

    private void ClickThrough_Click(object sender, RoutedEventArgs e) =>
        ClickThroughRequested?.Invoke();

    private void PauseResume_Click(object sender, RoutedEventArgs e) =>
        PauseResumeRequested?.Invoke();

    private void CopyThreeMin_Click(object sender, RoutedEventArgs e) =>
        CopyThreeMinRequested?.Invoke();

    private void Close_Click(object sender, RoutedEventArgs e) =>
        CloseRequested?.Invoke();
}
