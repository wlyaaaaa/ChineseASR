using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ChineseASR.CaptionOverlay.Models;

public enum CaptionThemePreset
{
    Dark,
    Light,
    Cinema,
}

public sealed record ThemeDefaults(
    CaptionThemePreset Preset,
    string Key,
    string DisplayName,
    string ShortName,
    int DefaultOpacityPercent,
    bool DefaultStrokeEnabled);

public sealed class CaptionSettings
{
    public const int CurrentVersion = 3;
    public const int MinFontSize = 16;
    public const int MaxFontSize = 56;
    public const int MinOpacityPercent = 0;
    public const int MaxOpacityPercent = 95;
    public const int FontStep = 2;
    public const int OpacityStep = 10;

    [JsonPropertyName("v")]
    public int Version { get; set; } = CurrentVersion;

    [JsonPropertyName("x")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? X { get; set; }

    [JsonPropertyName("y")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? Y { get; set; }

    [JsonPropertyName("w")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? W { get; set; }

    [JsonPropertyName("h")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? H { get; set; }

    [JsonPropertyName("size")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? FontSize { get; set; }

    [JsonPropertyName("theme")]
    public string Theme { get; set; } = "dark";

    [JsonPropertyName("opacity")]
    public int OpacityPercent { get; set; } = 72;

    [JsonPropertyName("stroke")]
    public bool StrokeEnabled { get; set; } = false;

    [JsonPropertyName("topmost")]
    public bool Topmost { get; set; } = true;

    [JsonIgnore]
    public bool MigratedFromPhysicalPixels { get; set; }

    public static readonly IReadOnlyDictionary<CaptionThemePreset, ThemeDefaults> Themes =
        new Dictionary<CaptionThemePreset, ThemeDefaults>
        {
            [CaptionThemePreset.Dark] = new(CaptionThemePreset.Dark, "dark", "深色半透", "深色", 72, false),
            [CaptionThemePreset.Light] = new(CaptionThemePreset.Light, "light", "浅色磨砂", "浅色", 85, false),
            [CaptionThemePreset.Cinema] = new(CaptionThemePreset.Cinema, "cinema", "无框影院", "影院", 0, true),
        };

    public static CaptionThemePreset ParseTheme(string? key) => key?.Trim().ToLowerInvariant() switch
    {
        "light" => CaptionThemePreset.Light,
        "cinema" => CaptionThemePreset.Cinema,
        _ => CaptionThemePreset.Dark,
    };

    public static string ThemeToKey(CaptionThemePreset preset) => Themes[preset].Key;

    public static int ClampFontSize(int size) => Math.Clamp(size, MinFontSize, MaxFontSize);

    public static int ClampOpacity(int opacityPercent) =>
        Math.Clamp(opacityPercent, MinOpacityPercent, MaxOpacityPercent);

    public static CaptionSettings CreateDefault() => new();

    public static CaptionSettings ParseJson(string? json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return CreateDefault();
        }

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                // Legacy v1 array [x, y, w, h, size]: reset to modern HiDPI centered-bottom defaults.
                return CreateDefault();
            }

            int version = ReadInt(root, "v") ?? 0;
            if (version == 2)
            {
                var migrated = CreateDefault();
                migrated.Version = CurrentVersion;
                migrated.X = ReadDouble(root, "x");
                migrated.Y = ReadDouble(root, "y");
                migrated.W = ReadDouble(root, "w");
                migrated.H = ReadDouble(root, "h");
                int? size = ReadInt(root, "size");
                if (size.HasValue)
                {
                    migrated.FontSize = ClampFontSize(size.Value);
                }

                migrated.MigratedFromPhysicalPixels = true;
                return migrated;
            }

            if (version == CurrentVersion)
            {
                var themePreset = ParseTheme(ReadString(root, "theme"));
                var defaults = Themes[themePreset];
                var settings = new CaptionSettings
                {
                    Version = CurrentVersion,
                    X = ReadDouble(root, "x"),
                    Y = ReadDouble(root, "y"),
                    W = ReadDouble(root, "w"),
                    H = ReadDouble(root, "h"),
                    Theme = defaults.Key,
                    OpacityPercent = ClampOpacity(ReadInt(root, "opacity") ?? defaults.DefaultOpacityPercent),
                    StrokeEnabled = ReadBool(root, "stroke") ?? defaults.DefaultStrokeEnabled,
                    Topmost = ReadBool(root, "topmost") ?? true,
                };
                int? size = ReadInt(root, "size");
                if (size.HasValue)
                {
                    settings.FontSize = ClampFontSize(size.Value);
                }

                return settings;
            }

            return CreateDefault();
        }
        catch (JsonException)
        {
            return CreateDefault();
        }
    }

    public static CaptionSettings LoadFromFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            return CreateDefault();
        }

        try
        {
            return ParseJson(File.ReadAllText(path));
        }
        catch (IOException)
        {
            return CreateDefault();
        }
    }

    public string ToJson()
    {
        Version = CurrentVersion;
        OpacityPercent = ClampOpacity(OpacityPercent);
        Theme = ThemeToKey(ParseTheme(Theme));
        if (FontSize.HasValue)
        {
            FontSize = ClampFontSize(FontSize.Value);
        }

        return JsonSerializer.Serialize(this, new JsonSerializerOptions
        {
            WriteIndented = false,
        });
    }

    public void SaveToFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }

        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string temp = $"{path}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        File.WriteAllText(temp, ToJson());
        File.Move(temp, path, overwrite: true);
    }

    private static int? ReadInt(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var prop))
        {
            return null;
        }

        if (prop.ValueKind == JsonValueKind.Number && prop.TryGetInt32(out int intVal))
        {
            return intVal;
        }

        if (prop.ValueKind == JsonValueKind.Number && prop.TryGetDouble(out double dblVal) && double.IsFinite(dblVal))
        {
            return (int)Math.Round(dblVal);
        }

        return null;
    }

    private static double? ReadDouble(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var prop))
        {
            return null;
        }

        if (prop.ValueKind == JsonValueKind.Number && prop.TryGetDouble(out double dblVal) && double.IsFinite(dblVal))
        {
            return dblVal;
        }

        return null;
    }

    private static bool? ReadBool(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var prop))
        {
            return null;
        }

        return prop.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => null,
        };
    }

    private static string? ReadString(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out var prop) || prop.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        return prop.GetString();
    }
}
