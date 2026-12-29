using System.ComponentModel;
using System.Runtime.CompilerServices;

namespace ChineseASR.CaptionOverlay.ViewModels;

public sealed class CaptionLineViewModel : INotifyPropertyChanged
{
    private string _text = string.Empty;
    private bool _isReplayable;
    private bool _isReplaying;
    private int _replaySeconds;
    private bool _isDimmed;

    public CaptionLineViewModel(int id, string text, bool isReplayable)
    {
        Id = id;
        _text = text;
        _isReplayable = isReplayable;
    }

    public int Id { get; }

    public string Text
    {
        get => _text;
        set => SetField(ref _text, value);
    }

    public bool IsReplayable
    {
        get => _isReplayable;
        set => SetField(ref _isReplayable, value);
    }

    public bool IsReplaying
    {
        get => _isReplaying;
        set
        {
            if (SetField(ref _isReplaying, value))
            {
                OnPropertyChanged(nameof(ReplayPillText));
            }
        }
    }

    public int ReplaySeconds
    {
        get => _replaySeconds;
        set
        {
            int clamped = Math.Max(0, value);
            if (SetField(ref _replaySeconds, clamped))
            {
                OnPropertyChanged(nameof(ReplayPillText));
            }
        }
    }

    public bool IsDimmed
    {
        get => _isDimmed;
        set => SetField(ref _isDimmed, value);
    }

    public string ReplayPillText => $"停止回听 {ReplaySeconds / 60}:{ReplaySeconds % 60:D2}";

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
