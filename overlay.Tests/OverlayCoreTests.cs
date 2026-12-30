using System.IO;
using System.Text.Json;
using System.Windows.Input;
using System.Windows.Media;
using ChineseASR.CaptionOverlay.Models;
using ChineseASR.CaptionOverlay.Services;
using ChineseASR.CaptionOverlay.ViewModels;
using Xunit;

namespace ChineseASR.CaptionOverlay.Tests;

public sealed class OverlayCoreTests
{
    [Fact]
    public void FontSize_ClampsTo16Through56_AndHandlesMainAndNumpadCtrlZoomKeys()
    {
        var vm = new OverlayViewModel { DefaultFontSize = 24, FontSize = 24 };

        // Main keyboard Ctrl+- / Ctrl+= / Ctrl+0
        Assert.True(vm.HandleZoomKey(Key.OemMinus, ModifierKeys.Control));
        Assert.Equal(22, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.OemPlus, ModifierKeys.Control));
        Assert.Equal(24, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.OemPlus, ModifierKeys.Control | ModifierKeys.Shift));
        Assert.Equal(26, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.D0, ModifierKeys.Control));
        Assert.Equal(24, vm.FontSize);

        // Numpad Ctrl+Add / Ctrl+Subtract / Ctrl+NumPad0
        Assert.True(vm.HandleZoomKey(Key.Add, ModifierKeys.Control));
        Assert.Equal(26, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.Subtract, ModifierKeys.Control));
        Assert.Equal(24, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.Subtract, ModifierKeys.Control));
        Assert.Equal(22, vm.FontSize);

        Assert.True(vm.HandleZoomKey(Key.NumPad0, ModifierKeys.Control));
        Assert.Equal(24, vm.FontSize);

        // Chinese IME Key.ImeProcessed wrapping main & numpad zoom keys
        Assert.Equal(Key.OemMinus, OverlayViewModel.ResolveKey(Key.ImeProcessed, Key.OemMinus));
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.OemMinus));
        Assert.Equal(22, vm.FontSize);
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.OemPlus));
        Assert.Equal(24, vm.FontSize);
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.Add));
        Assert.Equal(26, vm.FontSize);
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.Subtract));
        Assert.Equal(24, vm.FontSize);
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.D0));
        Assert.Equal(24, vm.FontSize);
        Assert.True(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.Control, Key.NumPad0));
        Assert.Equal(24, vm.FontSize);

        // Non-Ctrl keys must not zoom
        Assert.False(vm.HandleZoomKey(Key.OemPlus, ModifierKeys.None));
        Assert.False(vm.HandleZoomKey(Key.Add, ModifierKeys.Alt));
        Assert.False(vm.HandleZoomKey(Key.ImeProcessed, ModifierKeys.None, Key.OemPlus));
        Assert.Equal(24, vm.FontSize);

        // Clamping at boundaries [16, 56]
        vm.AdjustFontSize(100);
        Assert.Equal(56, vm.FontSize);

        vm.AdjustFontSize(-100);
        Assert.Equal(16, vm.FontSize);
    }

    [Fact]
    public void Opacity_ClampsTo0Through95_AndOnlyChangesCardAlphaLeavingTextOpaque()
    {
        var vm = new OverlayViewModel();
        Assert.Equal(85, vm.OpacityPercent);

        vm.OpacityPercent = 120;
        Assert.Equal(95, vm.OpacityPercent);

        vm.OpacityPercent = -20;
        Assert.Equal(0, vm.OpacityPercent);

        var cardBrush = Assert.IsType<SolidColorBrush>(vm.CardBackgroundBrush);
        var textBrush = Assert.IsType<SolidColorBrush>(vm.PrimaryTextBrush);
        Assert.Equal(0, cardBrush.Color.A);
        Assert.Equal(255, textBrush.Color.A);

        vm.AdjustOpacity(10);
        Assert.Equal(10, vm.OpacityPercent);
        vm.AdjustOpacity(100);
        Assert.Equal(95, vm.OpacityPercent);
        vm.AdjustOpacity(-200);
        Assert.Equal(0, vm.OpacityPercent);
    }

    [Fact]
    public void ThemePresets_SwitchOpacityStrokeAndBrushesCleanlyInOneClick()
    {
        var vm = new OverlayViewModel();

        // Light frosted warm paper default
        Assert.Equal(CaptionThemePreset.Light, vm.ThemePreset);
        Assert.True(vm.IsLightTheme);
        Assert.Equal(85, vm.OpacityPercent);
        Assert.False(vm.StrokeEnabled);
        Assert.Equal(0.0, vm.EffectiveStrokeThickness);
        var lightCard = Assert.IsType<SolidColorBrush>(vm.CardBackgroundBrush);
        Assert.Equal(0xFA, lightCard.Color.R);
        Assert.Equal(0xF9, lightCard.Color.G);
        Assert.Equal(0xF5, lightCard.Color.B);

        // Dark translucent optional preset
        vm.SelectTheme(CaptionThemePreset.Dark);
        Assert.True(vm.IsDarkTheme);
        Assert.Equal(72, vm.OpacityPercent);
        Assert.False(vm.StrokeEnabled);
        var darkCard = Assert.IsType<SolidColorBrush>(vm.CardBackgroundBrush);
        Assert.Equal(0x14, darkCard.Color.R);
        Assert.Equal(0x18, darkCard.Color.G);
        Assert.Equal(0x1F, darkCard.Color.B);

        // Frameless cinema: 0% background + crisp StrokeDecorator outline ON
        vm.SelectTheme(CaptionThemePreset.Cinema);
        Assert.True(vm.IsCinemaTheme);
        Assert.Equal(0, vm.OpacityPercent);
        Assert.True(vm.StrokeEnabled);
        Assert.True(vm.EffectiveStrokeThickness >= 2.8);
        var cinemaCard = Assert.IsType<SolidColorBrush>(vm.CardBackgroundBrush);
        Assert.Equal(0, cinemaCard.Color.A);

        // Stroke toggle still works independently in Light and Dark themes
        vm.SelectTheme(CaptionThemePreset.Light);
        vm.StrokeEnabled = true;
        Assert.True(vm.EffectiveStrokeThickness >= 2.2);

        vm.SelectTheme(CaptionThemePreset.Dark);
        vm.StrokeEnabled = true;
        Assert.True(vm.EffectiveStrokeThickness >= 2.2);
    }

    [Fact]
    public void Placement_ComputesHiDpiBottomCenterDefaults_AndClampsUnpluggedMonitorBackToPrimary()
    {
        var primary = new MonitorWorkArea(0, 0, 1920, 1040, IsPrimary: true, DpiScale: 1.5);
        var secondary = new MonitorWorkArea(-1600, 0, 1600, 900, IsPrimary: false, DpiScale: 1.0);

        var defaults = WindowPlacementCalculator.ComputeDefault(primary);
        Assert.Equal(Math.Round(1920 * 0.48), defaults.Width);
        Assert.Equal(Math.Round((1920 - defaults.Width) / 2.0), defaults.Left);
        Assert.Equal(1040 - defaults.Height - WindowPlacementCalculator.BottomMargin, defaults.Top);
        Assert.InRange(defaults.FontSize, 22, 28);

        // Saved on secondary monitor while secondary is plugged in
        var onSecondary = new CaptionSettings { Version = 3, X = -1200, Y = 400, W = 800, H = 220, FontSize = 26 };
        var placedSecondary = WindowPlacementCalculator.Resolve(onSecondary, new[] { primary, secondary });
        Assert.Equal(-1200, placedSecondary.Left);
        Assert.Equal(400, placedSecondary.Top);
        Assert.Equal(800, placedSecondary.Width);
        Assert.Equal(220, placedSecondary.Height);
        Assert.Equal(26, placedSecondary.FontSize);

        // Secondary unplugged -> gracefully clamped & recentered onto primary work area
        var fallback = WindowPlacementCalculator.Resolve(onSecondary, new[] { primary });
        Assert.Equal(Math.Round((1920 - 800) / 2.0), fallback.Left);
        Assert.Equal(1040 - 220 - WindowPlacementCalculator.BottomMargin, fallback.Top);
        Assert.Equal(800, fallback.Width);
        Assert.Equal(220, fallback.Height);
        Assert.Equal(26, fallback.FontSize);
    }

    [Fact]
    public void CaptionSettings_MigratesV1AndV2ToV3Gracefully()
    {
        // ParseTheme falls back to Light for null/empty/unknown, preserving dark/cinema switches
        Assert.Equal(CaptionThemePreset.Light, CaptionSettings.ParseTheme(null));
        Assert.Equal(CaptionThemePreset.Light, CaptionSettings.ParseTheme(""));
        Assert.Equal(CaptionThemePreset.Light, CaptionSettings.ParseTheme("unknown"));
        Assert.Equal(CaptionThemePreset.Light, CaptionSettings.ParseTheme("light"));
        Assert.Equal(CaptionThemePreset.Dark, CaptionSettings.ParseTheme("dark"));
        Assert.Equal(CaptionThemePreset.Cinema, CaptionSettings.ParseTheme("cinema"));

        // Legacy v1 array resets to defaults (Light 85%)
        var fromV1 = CaptionSettings.ParseJson("[1778,1336,1070,372,21]");
        Assert.Equal(3, fromV1.Version);
        Assert.Null(fromV1.X);
        Assert.Equal("light", fromV1.Theme);
        Assert.Equal(85, fromV1.OpacityPercent);
        Assert.False(fromV1.StrokeEnabled);

        // Legacy v2 object migrates geometry/size (converting physical px on HiDPI) and fills v3 Light defaults
        var fromV2 = CaptionSettings.ParseJson("""{"v": 2, "x": 727, "y": 765, "w": 1061, "h": 217, "size": 28}""");
        Assert.Equal(3, fromV2.Version);
        Assert.True(fromV2.MigratedFromPhysicalPixels);
        Assert.Equal(28, fromV2.FontSize);
        Assert.Equal("light", fromV2.Theme);
        Assert.Equal(85, fromV2.OpacityPercent);
        Assert.False(fromV2.StrokeEnabled);
        Assert.True(fromV2.Topmost);

        // v3 with missing/unknown theme falls back to Light 85%, while explicit dark stays Dark 72%
        var v3MissingTheme = CaptionSettings.ParseJson("""{"v": 3}""");
        Assert.Equal("light", v3MissingTheme.Theme);
        Assert.Equal(85, v3MissingTheme.OpacityPercent);
        Assert.False(v3MissingTheme.StrokeEnabled);

        var v3ExplicitDark = CaptionSettings.ParseJson("""{"v": 3, "theme": "dark"}""");
        Assert.Equal("dark", v3ExplicitDark.Theme);
        Assert.Equal(72, v3ExplicitDark.OpacityPercent);
        Assert.False(v3ExplicitDark.StrokeEnabled);

        // Resolve v2 migrated settings on 1.5x HiDPI monitor
        var primaryHiDpi = new MonitorWorkArea(0, 0, 1707, 928, IsPrimary: true, DpiScale: 1.5);
        var resolved = WindowPlacementCalculator.Resolve(fromV2, new[] { primaryHiDpi });
        Assert.InRange(resolved.Width, 700, 715); // 1061 / 1.5 ≈ 707.3
        Assert.Equal(WindowPlacementCalculator.MinHeight, resolved.Height); // 217 / 1.5 ≈ 144.6 -> clamped to MinHeight 148
        Assert.Equal(28, resolved.FontSize);

        // Round-trip v3 persistence
        var tempPath = Path.Combine(Path.GetTempPath(), $"caption_v3_{Guid.NewGuid():N}.json");
        try
        {
            var v3 = new CaptionSettings
            {
                Version = 3,
                X = 500,
                Y = 700,
                W = 900,
                H = 240,
                FontSize = 30,
                Theme = "cinema",
                OpacityPercent = 15,
                StrokeEnabled = true,
                Topmost = false,
            };
            v3.SaveToFile(tempPath);
            var reloaded = CaptionSettings.LoadFromFile(tempPath);
            Assert.Equal(3, reloaded.Version);
            Assert.Equal("cinema", reloaded.Theme);
            Assert.Equal(15, reloaded.OpacityPercent);
            Assert.True(reloaded.StrokeEnabled);
            Assert.False(reloaded.Topmost);
            Assert.Equal(30, reloaded.FontSize);
            Assert.Equal(500, reloaded.X);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }

    [Fact]
    public void StateReconciliation_TracksReplayabilityFlagsActivePillAndCopyNotice()
    {
        var vm = new OverlayViewModel();
        vm.ApplyServerMessage(new ServerMessage
        {
            Type = "state",
            Running = true,
            Items = new List<CaptionItemDto>
            {
                new() { Id = 1, Text = "超过两分钟不可回听", Replayable = false },
                new() { Id = 2, Text = "两分钟内可回听", Replayable = true },
                new() { Id = 3, Text = "最新一句", Replayable = true },
            },
            ReplayingId = 2,
            ReplaySec = 65,
        });

        Assert.Equal(3, vm.Lines.Count);
        Assert.False(vm.Lines[0].IsReplayable);
        Assert.True(vm.Lines[0].IsDimmed);
        Assert.True(vm.Lines[1].IsReplayable);
        Assert.True(vm.Lines[1].IsReplaying);
        Assert.Equal("停止回听 1:05", vm.Lines[1].ReplayPillText);
        Assert.False(vm.Lines[2].IsDimmed);

        vm.ApplyServerMessage(new ServerMessage { Type = "copy_result", Notice = "已复制", Text = "最新一句" });
        Assert.Equal("已复制", vm.CopyNotice);
        Assert.Equal("已复制", vm.CopyButtonLabel);
    }

    [Fact]
    public async Task JsonlProtocol_RoundTripsStateReplayAndCopyCommandsCleanly()
    {
        var inputLines = string.Join('\n', new[]
        {
            """{"type":"state","running":true,"status":"","skip_notice":"","draft":"正在说","items":[{"id":1,"text":"第一句","replayable":false},{"id":2,"text":"第二句","replayable":true}],"replaying_id":2,"replay_sec":4}""",
            """{"type":"copy_result","notice":"已复制","text":"第一句\n第二句"}""",
            """{"type":"quit"}""",
        }) + "\n";

        using var reader = new StringReader(inputLines);
        using var writer = new StringWriter();
        using var host = new JsonlProtocolHost(reader, writer);

        var vm = new OverlayViewModel();
        var received = new List<ServerMessage>();
        var eof = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        host.MessageReceived += msg =>
        {
            received.Add(msg);
            vm.ApplyServerMessage(msg);
            if (msg.Type == "state")
            {
                host.SendCommand("replay", id: 2);
                host.SendCommand("copy_3min");
            }
        };
        host.EndOfStream += () => eof.TrySetResult();

        host.Start();
        await eof.Task.WaitAsync(TimeSpan.FromSeconds(3));

        Assert.Equal(3, received.Count);
        Assert.Equal(2, vm.Lines.Count);
        Assert.False(vm.Lines[0].IsReplayable);
        Assert.True(vm.Lines[1].IsReplayable);
        Assert.True(vm.Lines[1].IsReplaying);
        Assert.Equal("停止回听 0:04", vm.Lines[1].ReplayPillText);
        Assert.Equal("正在说", vm.DraftText);
        Assert.Equal("已复制", vm.CopyNotice);

        var outbound = writer.ToString()
            .Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Select(line => JsonDocument.Parse(line).RootElement)
            .ToList();
        Assert.Equal(2, outbound.Count);
        Assert.Equal("replay", outbound[0].GetProperty("cmd").GetString());
        Assert.Equal(2, outbound[0].GetProperty("id").GetInt32());
        Assert.Equal("copy_3min", outbound[1].GetProperty("cmd").GetString());
    }
}
