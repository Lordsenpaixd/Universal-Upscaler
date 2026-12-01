using System.Runtime.InteropServices;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace UniversalUpscaler.WinUI;

/// <summary>
/// Ponto de entrada próprio (no lugar do Main gerado pelo XAML) para registrar qualquer
/// falha de inicialização em log e mostrá-la numa caixa de mensagem, em vez de o app
/// simplesmente não abrir.
/// </summary>
public static class Program
{
    public static string CrashLogPath
    {
        get
        {
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "UniversalUpscaler", "logs");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, "winui-crash.log");
        }
    }

    [STAThread]
    public static int Main(string[] args)
    {
        AppDomain.CurrentDomain.UnhandledException += (_, e) => Report(e.ExceptionObject as Exception, "AppDomain");
        try
        {
            WinRT.ComWrappersSupport.InitializeComWrappers();
            Application.Start(p =>
            {
                var context = new DispatcherQueueSynchronizationContext(DispatcherQueue.GetForCurrentThread());
                SynchronizationContext.SetSynchronizationContext(context);
                _ = new App();
            });
            return 0;
        }
        catch (Exception ex)
        {
            Report(ex, "Main");
            return 1;
        }
    }

    public static void Report(Exception? ex, string where, bool showDialog = true)
    {
        var text = $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] {where}: {ex}\n";
        if (ex is null)
        {
            try { File.AppendAllText(CrashLogPath, text); } catch (Exception) { }
            return;
        }
        try { File.AppendAllText(CrashLogPath, text + "\n"); } catch (Exception) { }
        Console.Error.WriteLine(text);
        if (showDialog && Environment.GetEnvironmentVariable("UU_NO_DIALOG") != "1")
        {
            MessageBoxW(IntPtr.Zero,
                $"O Universal Upscaler (WinUI 3) encontrou um erro.\n\n{ex?.GetType().Name}: {ex?.Message}\n\n" +
                $"Detalhes em:\n{CrashLogPath}\n\nUse a interface alternativa: .venv\\Scripts\\pythonw.exe -m universal_upscaler.gui",
                "Universal Upscaler", 0x10);
        }
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int MessageBoxW(IntPtr hWnd, string text, string caption, uint type);
}
