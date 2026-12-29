using System.IO;
using System.Text;
using ChineseASR.CaptionOverlay.Models;

namespace ChineseASR.CaptionOverlay.Services;

public sealed class JsonlProtocolHost : IDisposable
{
    private readonly TextReader _reader;
    private readonly TextWriter _writer;
    private readonly object _writeLock = new();
    private readonly CancellationTokenSource _cts = new();
    private Task? _readTask;
    private bool _disposed;

    public JsonlProtocolHost(TextReader? reader = null, TextWriter? writer = null)
    {
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        _reader = reader ?? new StreamReader(Console.OpenStandardInput(), utf8NoBom, detectEncodingFromByteOrderMarks: true);
        _writer = writer ?? new StreamWriter(Console.OpenStandardOutput(), utf8NoBom) { AutoFlush = true };
    }

    public event Action<ServerMessage>? MessageReceived;
    public event Action? EndOfStream;

    public void Start()
    {
        if (_readTask != null)
        {
            return;
        }

        _readTask = Task.Run(ReadLoopAsync);
    }

    public void Send(OverlayCommand command)
    {
        lock (_writeLock)
        {
            if (_disposed)
            {
                return;
            }

            try
            {
                _writer.WriteLine(ProtocolJson.SerializeCommand(command));
                _writer.Flush();
            }
            catch (IOException)
            {
                // Parent pipe closed.
            }
            catch (ObjectDisposedException)
            {
                // Disposed during shutdown.
            }
        }
    }

    public void SendCommand(string cmd, int? id = null, object? snapshot = null) =>
        Send(new OverlayCommand { Cmd = cmd, Id = id, Snapshot = snapshot });

    private async Task ReadLoopAsync()
    {
        try
        {
            while (!_cts.IsCancellationRequested)
            {
                string? line = await _reader.ReadLineAsync().ConfigureAwait(false);
                if (line == null)
                {
                    break;
                }

                var msg = ProtocolJson.DeserializeServerMessage(line);
                if (msg != null)
                {
                    MessageReceived?.Invoke(msg);
                }
            }
        }
        catch (IOException)
        {
            // Pipe closed cleanly.
        }
        catch (ObjectDisposedException)
        {
            // Shutdown in progress.
        }
        finally
        {
            EndOfStream?.Invoke();
        }
    }

    public Task WaitForCompletionAsync() => _readTask ?? Task.CompletedTask;

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _cts.Cancel();
        _cts.Dispose();
    }
}
