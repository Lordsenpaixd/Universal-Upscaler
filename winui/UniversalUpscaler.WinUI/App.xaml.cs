using Microsoft.UI.Xaml;

namespace UniversalUpscaler.WinUI;

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        InitializeComponent();
        UnhandledException += (_, e) =>
        {
            Program.Report(e.Exception, "UI");
            e.Handled = true;
        };
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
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
