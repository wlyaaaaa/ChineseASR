// Adapted from SakiRinn/LiveCaptions-Translator (src/controls/StrokeDecorator.cs),
// Copyright 2024 SakiRinn and other contributors, licensed under Apache-2.0.
// Modified for ChineseASR: fast native rendering path when StrokeThickness <= 0,
// safe line-wrap geometry bounds without vertical clipping, and leak-free listener lifecycle.

using System.ComponentModel;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;

namespace ChineseASR.CaptionOverlay.Controls;

public class StrokeDecorator : Decorator
{
    public static readonly DependencyProperty StrokeProperty = DependencyProperty.Register(
        nameof(Stroke),
        typeof(Brush),
        typeof(StrokeDecorator),
        new FrameworkPropertyMetadata(Brushes.Black, FrameworkPropertyMetadataOptions.AffectsRender));

    public static readonly DependencyProperty StrokeThicknessProperty = DependencyProperty.Register(
        nameof(StrokeThickness),
        typeof(double),
        typeof(StrokeDecorator),
        new FrameworkPropertyMetadata(
            0.0,
            FrameworkPropertyMetadataOptions.AffectsRender | FrameworkPropertyMetadataOptions.AffectsArrange,
            OnStrokeThicknessChanged));

    private TextBlock? _trackedTextBlock;

    public StrokeDecorator()
    {
        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
    }

    public Brush Stroke
    {
        get => (Brush)GetValue(StrokeProperty);
        set => SetValue(StrokeProperty, value);
    }

    public double StrokeThickness
    {
        get => (double)GetValue(StrokeThicknessProperty);
        set => SetValue(StrokeThicknessProperty, value);
    }

    private static void OnStrokeThicknessChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is StrokeDecorator decorator && decorator.Child is UIElement child)
        {
            double thickness = (double)e.NewValue;
            child.Opacity = thickness > 0.01 ? 0.0 : 1.0;
        }
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        if (Child is TextBlock tb && _trackedTextBlock == null)
        {
            _trackedTextBlock = tb;
            RegisterTextBlockListeners(tb);
            RegisterRunListeners(tb);
        }
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        if (_trackedTextBlock != null)
        {
            UnregisterTextBlockListeners(_trackedTextBlock);
            UnregisterRunListeners(_trackedTextBlock);
            _trackedTextBlock = null;
        }
    }

    protected override void OnVisualChildrenChanged(DependencyObject visualAdded, DependencyObject visualRemoved)
    {
        base.OnVisualChildrenChanged(visualAdded, visualRemoved);

        if (visualRemoved is TextBlock oldTextBlock && ReferenceEquals(oldTextBlock, _trackedTextBlock))
        {
            UnregisterTextBlockListeners(oldTextBlock);
            UnregisterRunListeners(oldTextBlock);
            _trackedTextBlock = null;
        }

        if (visualAdded is TextBlock newTextBlock)
        {
            _trackedTextBlock = newTextBlock;
            RegisterTextBlockListeners(newTextBlock);
            RegisterRunListeners(newTextBlock);
            newTextBlock.Opacity = StrokeThickness > 0.01 ? 0.0 : 1.0;
        }
    }

    protected override void OnRender(DrawingContext drawingContext)
    {
        if (StrokeThickness <= 0.01 || Child is not TextBlock textBlock)
        {
            base.OnRender(drawingContext);
            return;
        }

        var text = ExtractText(textBlock);
        if (string.IsNullOrEmpty(text))
        {
            return;
        }

        var pen = new Pen(Stroke, StrokeThickness)
        {
            DashCap = PenLineCap.Round,
            EndLineCap = PenLineCap.Round,
            LineJoin = PenLineJoin.Round,
            StartLineCap = PenLineCap.Round,
        };
        if (pen.CanFreeze)
        {
            pen.Freeze();
        }

        var typeface = new Typeface(
            textBlock.FontFamily,
            textBlock.FontStyle,
            textBlock.FontWeight,
            textBlock.FontStretch);

        var dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        if (dpi <= 0)
        {
            dpi = 1.0;
        }

        double maxTextWidth = textBlock.ActualWidth > 0
            ? Math.Max(1.0, textBlock.ActualWidth - textBlock.Padding.Left - textBlock.Padding.Right + 0.5)
            : double.MaxValue;

        var formattedText = new FormattedText(
            text,
            CultureInfo.CurrentUICulture,
            textBlock.FlowDirection,
            typeface,
            textBlock.FontSize,
            textBlock.Foreground,
            dpi)
        {
            TextAlignment = textBlock.TextAlignment,
            Trimming = textBlock.TextTrimming,
            MaxTextWidth = maxTextWidth,
            MaxTextHeight = textBlock.TextTrimming != TextTrimming.None && textBlock.ActualHeight > 0
                ? textBlock.ActualHeight + 2.0
                : double.MaxValue,
        };

        if (!double.IsNaN(textBlock.LineHeight) && textBlock.LineHeight > 0)
        {
            formattedText.LineHeight = textBlock.LineHeight;
        }

        if (textBlock.TextWrapping == TextWrapping.NoWrap)
        {
            formattedText.MaxLineCount = 1;
        }

        if (textBlock.Inlines is { Count: > 0 })
        {
            int pos = 0;
            foreach (var run in textBlock.Inlines.OfType<Run>())
            {
                int len = (run.Text ?? string.Empty).Length;
                if (len == 0)
                {
                    continue;
                }

                formattedText.SetFontFamily(run.FontFamily ?? textBlock.FontFamily, pos, len);
                formattedText.SetFontSize(GetValue(run, Run.FontSizeProperty, textBlock.FontSize), pos, len);
                formattedText.SetFontWeight(GetValue(run, Run.FontWeightProperty, textBlock.FontWeight), pos, len);
                formattedText.SetFontStyle(GetValue(run, Run.FontStyleProperty, textBlock.FontStyle), pos, len);
                formattedText.SetFontStretch(GetValue(run, Run.FontStretchProperty, textBlock.FontStretch), pos, len);
                formattedText.SetForegroundBrush(run.Foreground ?? textBlock.Foreground, pos, len);
                pos += len;
            }
        }

        var origin = new Point(textBlock.Padding.Left, textBlock.Padding.Top);
        var geometry = formattedText.BuildGeometry(origin);
        drawingContext.DrawGeometry(null, pen, geometry);
        drawingContext.DrawText(formattedText, origin);
    }

    private static string ExtractText(TextBlock textBlock)
    {
        if (textBlock.Inlines is { Count: > 0 })
        {
            return string.Concat(textBlock.Inlines.OfType<Run>().Select(r => r.Text ?? string.Empty));
        }

        return textBlock.Text ?? string.Empty;
    }

    protected override Size MeasureOverride(Size constraint)
    {
        if (Child != null)
        {
            Child.Measure(constraint);
            return Child.DesiredSize;
        }

        return base.MeasureOverride(constraint);
    }

    protected override Size ArrangeOverride(Size arrangeSize)
    {
        if (Child != null)
        {
            Child.Opacity = StrokeThickness > 0.01 ? 0.0 : 1.0;
            Child.Arrange(new Rect(arrangeSize));
        }

        return arrangeSize;
    }

    private void RegisterTextBlockListeners(TextBlock textBlock)
    {
        RegisterPropertyListener(textBlock, TextBlock.TextProperty);
        RegisterPropertyListener(textBlock, TextBlock.FontSizeProperty);
        RegisterPropertyListener(textBlock, TextBlock.FontWeightProperty);
        RegisterPropertyListener(textBlock, TextBlock.FontStyleProperty);
        RegisterPropertyListener(textBlock, TextBlock.FontFamilyProperty);
        RegisterPropertyListener(textBlock, TextBlock.FontStretchProperty);
        RegisterPropertyListener(textBlock, TextBlock.ForegroundProperty);
        RegisterPropertyListener(textBlock, TextBlock.TextAlignmentProperty);
        RegisterPropertyListener(textBlock, TextBlock.TextTrimmingProperty);
        RegisterPropertyListener(textBlock, TextBlock.TextWrappingProperty);
        RegisterPropertyListener(textBlock, TextBlock.LineHeightProperty);
    }

    private void UnregisterTextBlockListeners(TextBlock textBlock)
    {
        UnregisterPropertyListener(textBlock, TextBlock.TextProperty);
        UnregisterPropertyListener(textBlock, TextBlock.FontSizeProperty);
        UnregisterPropertyListener(textBlock, TextBlock.FontWeightProperty);
        UnregisterPropertyListener(textBlock, TextBlock.FontStyleProperty);
        UnregisterPropertyListener(textBlock, TextBlock.FontFamilyProperty);
        UnregisterPropertyListener(textBlock, TextBlock.FontStretchProperty);
        UnregisterPropertyListener(textBlock, TextBlock.ForegroundProperty);
        UnregisterPropertyListener(textBlock, TextBlock.TextAlignmentProperty);
        UnregisterPropertyListener(textBlock, TextBlock.TextTrimmingProperty);
        UnregisterPropertyListener(textBlock, TextBlock.TextWrappingProperty);
        UnregisterPropertyListener(textBlock, TextBlock.LineHeightProperty);
    }

    private void RegisterRunListeners(TextBlock textBlock)
    {
        if (textBlock.Inlines == null)
        {
            return;
        }

        foreach (var run in textBlock.Inlines.OfType<Run>())
        {
            RegisterPropertyListener(run, Run.ForegroundProperty);
            RegisterPropertyListener(run, Run.FontSizeProperty);
            RegisterPropertyListener(run, Run.FontWeightProperty);
            RegisterPropertyListener(run, Run.FontStyleProperty);
            RegisterPropertyListener(run, Run.FontFamilyProperty);
            RegisterPropertyListener(run, Run.FontStretchProperty);
            RegisterPropertyListener(run, Run.TextDecorationsProperty);
        }
    }

    private void UnregisterRunListeners(TextBlock textBlock)
    {
        if (textBlock.Inlines == null)
        {
            return;
        }

        foreach (var run in textBlock.Inlines.OfType<Run>())
        {
            UnregisterPropertyListener(run, Run.ForegroundProperty);
            UnregisterPropertyListener(run, Run.FontSizeProperty);
            UnregisterPropertyListener(run, Run.FontWeightProperty);
            UnregisterPropertyListener(run, Run.FontStyleProperty);
            UnregisterPropertyListener(run, Run.FontFamilyProperty);
            UnregisterPropertyListener(run, Run.FontStretchProperty);
            UnregisterPropertyListener(run, Run.TextDecorationsProperty);
        }
    }

    private void RegisterPropertyListener(DependencyObject obj, DependencyProperty property)
    {
        var descriptor = DependencyPropertyDescriptor.FromProperty(property, obj.GetType());
        descriptor?.AddValueChanged(obj, OnTextBlockPropertyChanged);
    }

    private void UnregisterPropertyListener(DependencyObject obj, DependencyProperty property)
    {
        var descriptor = DependencyPropertyDescriptor.FromProperty(property, obj.GetType());
        descriptor?.RemoveValueChanged(obj, OnTextBlockPropertyChanged);
    }

    private void OnTextBlockPropertyChanged(object? sender, EventArgs e)
    {
        InvalidateVisual();
    }

    private static T GetValue<T>(DependencyObject obj, DependencyProperty property, T fallback)
    {
        return obj.ReadLocalValue(property) != DependencyProperty.UnsetValue
            ? (T)obj.GetValue(property)
            : fallback;
    }
}
