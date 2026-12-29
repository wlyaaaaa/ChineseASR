using System.Text.Json;
using System.Text.Json.Serialization;

namespace ChineseASR.CaptionOverlay.Models;

public sealed class CaptionItemDto
{
    [JsonPropertyName("id")]
    public int Id { get; set; }

    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;

    [JsonPropertyName("replayable")]
    public bool Replayable { get; set; }
}

public sealed class ServerMessage
{
    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("running")]
    public bool? Running { get; set; }

    [JsonPropertyName("status")]
    public string? Status { get; set; }

    [JsonPropertyName("skip_notice")]
    public string? SkipNotice { get; set; }

    [JsonPropertyName("draft")]
    public string? Draft { get; set; }

    [JsonPropertyName("items")]
    public List<CaptionItemDto>? Items { get; set; }

    [JsonPropertyName("replaying_id")]
    public int? ReplayingId { get; set; }

    [JsonPropertyName("replay_sec")]
    public int? ReplaySec { get; set; }

    [JsonPropertyName("notice")]
    public string? Notice { get; set; }

    [JsonPropertyName("text")]
    public string? Text { get; set; }

    // Used exclusively in --headless-protocol-test mode.
    [JsonPropertyName("test_action")]
    public string? TestAction { get; set; }

    [JsonPropertyName("id")]
    public int? Id { get; set; }
}

public sealed class OverlayCommand
{
    [JsonPropertyName("cmd")]
    public string Cmd { get; set; } = string.Empty;

    [JsonPropertyName("id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Id { get; set; }

    // Optional state snapshot payload for --headless-protocol-test dump.
    [JsonPropertyName("snapshot")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public object? Snapshot { get; set; }
}

public static class ProtocolJson
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static string SerializeCommand(OverlayCommand command) =>
        JsonSerializer.Serialize(command, Options);

    public static ServerMessage? DeserializeServerMessage(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }

        try
        {
            return JsonSerializer.Deserialize<ServerMessage>(line, Options);
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
