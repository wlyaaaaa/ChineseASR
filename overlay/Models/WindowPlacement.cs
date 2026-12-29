namespace ChineseASR.CaptionOverlay.Models;

public sealed record MonitorWorkArea(
    double Left,
    double Top,
    double Width,
    double Height,
    bool IsPrimary,
    double DpiScale = 1.0);

public sealed record ResolvedPlacement(
    double Left,
    double Top,
    double Width,
    double Height,
    int FontSize);

public static class WindowPlacementCalculator
{
    public const double MinWidth = 580;
    public const double MinHeight = 148;
    public const double BottomMargin = 56;
    public const double DefaultHeight = 236;

    public static ResolvedPlacement ComputeDefault(MonitorWorkArea primary)
    {
        double maxWidth = Math.Max(MinWidth, primary.Width - 24);
        double width = Math.Clamp(Math.Round(primary.Width * 0.48), Math.Min(680, maxWidth), Math.Min(1280, maxWidth));
        width = Math.Min(primary.Width, width);

        double height = Math.Min(primary.Height, Math.Max(MinHeight, Math.Min(DefaultHeight, primary.Height - 24)));
        double left = primary.Left + Math.Round((primary.Width - width) / 2.0);
        double top = primary.Top + Math.Max(0, primary.Height - height - BottomMargin);
        int fontSize = CaptionSettings.ClampFontSize((int)Math.Round(Math.Clamp(primary.Width / 76.0, 22, 28)));
        return new ResolvedPlacement(left, top, width, height, fontSize);
    }

    public static ResolvedPlacement Resolve(CaptionSettings settings, IReadOnlyList<MonitorWorkArea> monitors)
    {
        if (monitors == null || monitors.Count == 0)
        {
            return ComputeDefault(new MonitorWorkArea(0, 0, 1920, 1040, IsPrimary: true, DpiScale: 1.0));
        }

        var primary = monitors.FirstOrDefault(m => m.IsPrimary) ?? monitors[0];
        var defaults = ComputeDefault(primary);
        int fontSize = settings.FontSize.HasValue
            ? CaptionSettings.ClampFontSize(settings.FontSize.Value)
            : defaults.FontSize;

        if (!settings.X.HasValue || !settings.Y.HasValue || !settings.W.HasValue || !settings.H.HasValue)
        {
            return defaults with { FontSize = fontSize };
        }

        double x = settings.X.Value;
        double y = settings.Y.Value;
        double w = settings.W.Value;
        double h = settings.H.Value;

        // Legacy v2 stored physical pixels; convert to WPF DIPs via primary DPI scale.
        if (settings.MigratedFromPhysicalPixels && primary.DpiScale > 0.5)
        {
            x /= primary.DpiScale;
            y /= primary.DpiScale;
            w /= primary.DpiScale;
            h /= primary.DpiScale;
        }

        double centerX = x + w / 2.0;
        double centerY = y + h / 2.0;

        // Find a connected monitor containing the window's top-left or center.
        var target = monitors.FirstOrDefault(m => ContainsPoint(m, centerX, centerY))
            ?? monitors.FirstOrDefault(m => ContainsPoint(m, x, y));

        if (target == null)
        {
            // Saved monitor unplugged: clamp size to primary and place cleanly bottom-center.
            double clampedW = Math.Min(primary.Width, Math.Max(MinWidth, w));
            double clampedH = Math.Min(primary.Height, Math.Max(MinHeight, h));
            double fallbackLeft = primary.Left + Math.Round((primary.Width - clampedW) / 2.0);
            double fallbackTop = primary.Top + Math.Max(0, primary.Height - clampedH - BottomMargin);
            return new ResolvedPlacement(
                Math.Clamp(fallbackLeft, primary.Left, Math.Max(primary.Left, primary.Left + primary.Width - clampedW)),
                Math.Clamp(fallbackTop, primary.Top, Math.Max(primary.Top, primary.Top + primary.Height - clampedH)),
                clampedW,
                clampedH,
                fontSize);
        }

        double finalW = Math.Min(target.Width, Math.Max(MinWidth, w));
        double finalH = Math.Min(target.Height, Math.Max(MinHeight, h));
        double finalLeft = Math.Clamp(x, target.Left, Math.Max(target.Left, target.Left + target.Width - finalW));
        double finalTop = Math.Clamp(y, target.Top, Math.Max(target.Top, target.Top + target.Height - finalH));
        return new ResolvedPlacement(finalLeft, finalTop, finalW, finalH, fontSize);
    }

    public static bool IsCloseToDefault(ResolvedPlacement current, ResolvedPlacement defaults)
    {
        return Math.Abs(current.Left - defaults.Left) < 1.5
            && Math.Abs(current.Top - defaults.Top) < 1.5
            && Math.Abs(current.Width - defaults.Width) < 1.5
            && Math.Abs(current.Height - defaults.Height) < 1.5;
    }

    private static bool ContainsPoint(MonitorWorkArea monitor, double px, double py)
    {
        return px >= monitor.Left && px < monitor.Left + monitor.Width
            && py >= monitor.Top && py < monitor.Top + monitor.Height;
    }
}
