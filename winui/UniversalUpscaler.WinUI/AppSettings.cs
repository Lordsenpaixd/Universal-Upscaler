using System.Text.Json;

namespace UniversalUpscaler.WinUI;

/// <summary>Preferências salvas em %LOCALAPPDATA%\UniversalUpscaler\winui-settings.json.</summary>
public sealed class AppSettings
{
    public string Model { get; set; } = "anime-video";
    public string CustomModelPath { get; set; } = "";
    public double Denoise { get; set; } = 0.5;
    public int Resolution { get; set; } = 5;
    public string Codec { get; set; } = "hevc";
    public double Cq { get; set; } = 19;
    public string Preset { get; set; } = "p5";
    public string Container { get; set; } = "mkv";
    public string Backend { get; set; } = "auto";
    public string Tile { get; set; } = "auto";
    public string Priority { get; set; } = "above";
    public bool Overwrite { get; set; }
    public bool Deinterlace { get; set; }
    public double PreviewSeconds { get; set; } = 10;
    public double PreviewStart { get; set; } = 120;
    public string OutputDir { get; set; } = "";

    private static string FilePath
    {
        get
        {
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "UniversalUpscaler");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, "winui-settings.json");
        }
    }

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(FilePath))
                return JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(FilePath)) ?? new AppSettings();
        }
        catch (Exception) { /* arquivo corrompido: volta ao padrão */ }
        return new AppSettings();
    }

    public void Save()
    {
        try
        {
            File.WriteAllText(FilePath, JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception) { }
    }
}
