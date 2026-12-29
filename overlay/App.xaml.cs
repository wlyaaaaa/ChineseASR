using System.IO;
using System.Windows;
using ChineseASR.CaptionOverlay.Models;
using ChineseASR.CaptionOverlay.Services;
using ChineseASR.CaptionOverlay.ViewModels;
using ChineseASR.CaptionOverlay.Views;

namespace ChineseASR.CaptionOverlay;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        var args = e.Args;
        string? snapshotPath = GetOption(args, "--render-snapshot");
        if (!string.IsNullOrWhiteSpace(snapshotPath))
        {
            string theme = GetOption(args, "--theme") ?? "dark";
            string state = GetOption(args, "--state") ?? "idle";
            int? widthOverride = int.TryParse(GetOption(args, "--width"), out int parsedW) ? parsedW : null;
            try
            {
                OffscreenSnapshotRenderer.RenderToFile(snapshotPath, theme, state, widthOverride);
                Shutdown(0);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Snapshot render failed: {ex}");
                Shutdown(1);
            }

            return;
        }

        if (HasFlag(args, "--headless-protocol-test"))
        {
            RunHeadlessProtocolTest();
            return;
        }

        string prefsPath = GetOption(args, "--prefs")
            ?? Path.Combine(AppContext.BaseDirectory, "caption.json");

        var window = new OverlayWindow(prefsPath);
        MainWindow = window;
        window.Closed += (_, _) => Shutdown(0);
        window.Show();
    }

    private void RunHeadlessProtocolTest()
    {
        var vm = new OverlayViewModel();
        var host = new JsonlProtocolHost();
        var done = new ManualResetEventSlim(false);

        host.MessageReceived += msg =>
        {
            if (string.Equals(msg.Type, "quit", StringComparison.OrdinalIgnoreCase))
            {
                done.Set();
                return;
            }

            if (!string.IsNullOrWhiteSpace(msg.TestAction))
            {
                switch (msg.TestAction.Trim().ToLowerInvariant())
                {
                    case "copy_3min":
                        host.SendCommand("copy_3min");
                        break;
                    case "replay":
                        if (msg.Id.HasValue)
                        {
                            host.SendCommand("replay", id: msg.Id.Value);
                        }

                        break;
                    case "stop_replay":
                        host.SendCommand("stop_replay");
                        break;
                    case "dump":
                        host.SendCommand("state_dump", snapshot: vm.CreateDebugSnapshot());
                        break;
                    case "close":
                        host.SendCommand("close");
                        done.Set();
                        break;
                }

                return;
            }

            vm.ApplyServerMessage(msg);
        };

        host.EndOfStream += () => done.Set();
        host.Start();
        host.SendCommand("ready");

        Task.Run(() =>
        {
            done.Wait();
            host.Dispose();
            Dispatcher.BeginInvoke(() => Shutdown(0));
        });
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static string? GetOption(string[] args, string option)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], option, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
            {
                return args[i + 1];
            }
        }

        return null;
    }
}
