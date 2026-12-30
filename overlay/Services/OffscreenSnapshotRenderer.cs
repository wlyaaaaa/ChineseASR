using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using ChineseASR.CaptionOverlay.Models;
using ChineseASR.CaptionOverlay.ViewModels;
using ChineseASR.CaptionOverlay.Views;

namespace ChineseASR.CaptionOverlay.Services;

public static class OffscreenSnapshotRenderer
{
    public const int OverlayWidth = 960;
    public const int OverlayHeight = 236;
    public const int FramePadding = 32;

    public static void RenderToFile(string outputPath, string? themeArg, string stateArg, int? widthOverride = null)
    {
        string state = (stateArg ?? "idle").Trim().ToLowerInvariant();
        int overlayWidth = widthOverride.HasValue
            ? Math.Max((int)WindowPlacementCalculator.MinWidth, widthOverride.Value)
            : OverlayWidth;

        var vm = new OverlayViewModel();
        if (string.IsNullOrWhiteSpace(themeArg))
        {
            vm.ApplySettings(CaptionSettings.CreateDefault(), 24);
        }
        else
        {
            vm.DefaultFontSize = 24;
            vm.SelectTheme(CaptionSettings.ParseTheme(themeArg));
            vm.FontSize = 24;
            vm.Topmost = true;
        }

        var sampleState = new ServerMessage
        {
            Type = "state",
            Running = true,
            Status = string.Empty,
            SkipNotice = string.Empty,
            Draft = "接下来检查无框影院描边与鼠标穿透锁的显示效果…",
            Items = new List<CaptionItemDto>
            {
                new() { Id = 1, Text = "我们先看今天下午的架构评审，重点确认实时字幕的延迟和清晰度。", Replayable = true },
                new() { Id = 2, Text = "刚才这段用 WASAPI 环回采集，SenseVoiceSmall CPU 约四百毫秒出草稿。", Replayable = true },
            },
            ReplayingId = state == "replay" ? 2 : null,
            ReplaySec = state == "replay" ? 2 : 0,
        };
        vm.ApplyServerMessage(sampleState);

        vm.IsHovered = state == "hover";

        int totalWidth = overlayWidth + FramePadding * 2;
        int totalHeight = OverlayHeight + FramePadding * 2;

        var host = new Grid
        {
            Width = totalWidth,
            Height = totalHeight,
            Background = CreatePreviewBackdrop(),
        };

        var band = new Border
        {
            Height = 76,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 20, 0, 0),
            Background = new LinearGradientBrush(
                Color.FromArgb(0x55, 0xE2, 0xEC, 0xF7),
                Color.FromArgb(0x30, 0x62, 0x7D, 0x9B),
                new Point(0, 0),
                new Point(1, 0)),
        };
        host.Children.Add(band);

        var overlayView = new OverlayView
        {
            DataContext = vm,
            Width = overlayWidth,
            Height = OverlayHeight,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        overlayView.UpdateResponsiveControls(overlayWidth);
        host.Children.Add(overlayView);

        var size = new Size(totalWidth, totalHeight);
        host.Measure(size);
        host.Arrange(new Rect(size));
        host.UpdateLayout();

        // Render at 1.5x (144 DPI) for crisp HiDPI typography inspection.
        const double dpi = 144.0;
        int pixelWidth = (int)Math.Round(totalWidth * dpi / 96.0);
        int pixelHeight = (int)Math.Round(totalHeight * dpi / 96.0);

        var rtb = new RenderTargetBitmap(pixelWidth, pixelHeight, dpi, dpi, PixelFormats.Pbgra32);
        rtb.Render(host);

        var dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(rtb));
        using var fs = File.Create(outputPath);
        encoder.Save(fs);
    }

    private static Brush CreatePreviewBackdrop()
    {
        return new LinearGradientBrush
        {
            StartPoint = new Point(0, 0),
            EndPoint = new Point(1, 1),
            GradientStops = new GradientStopCollection
            {
                new(Color.FromRgb(0x2B, 0x39, 0x4E), 0.0),
                new(Color.FromRgb(0x56, 0x6C, 0x86), 0.48),
                new(Color.FromRgb(0x2C, 0x38, 0x46), 1.0),
            },
        };
    }
}
