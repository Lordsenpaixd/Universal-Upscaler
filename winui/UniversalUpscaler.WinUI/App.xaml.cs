using Microsoft.UI.Xaml;

namespace UniversalUpscaler.WinUI;

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        InitializeComponent();
        DebugSettings.XamlResourceReferenceFailed += (_, e) => Program.Report(null, "Recurso XAML não encontrado: " + e.Message);
        UnhandledException += (_, e) =>
        {
            Program.Report(e.Exception, "UI");
            e.Handled = true;
        };
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        if (Environment.GetEnvironmentVariable("UU_XAML_SELFTEST") == "1")
        {
            XamlSelfTest.Run();
            Exit();
            return;
        }
        try
        {
            _window = new MainWindow();
            _window.Activate();
        }
        catch (Exception ex)
        {
            Program.Report(ex, "OnLaunched");
            Exit();
        }
    }
}
