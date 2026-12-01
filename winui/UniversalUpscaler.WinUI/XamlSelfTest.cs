using System.Text.RegularExpressions;
using Microsoft.UI.Xaml.Markup;

namespace UniversalUpscaler.WinUI;

/// <summary>
/// Diagnóstico (UU_XAML_SELFTEST=1): carrega o MainWindow.xaml com XamlReader, que informa
/// linha/posição de erros de XAML — o InitializeComponent só diz "XAML parsing failed".
/// </summary>
internal static class XamlSelfTest
{
    public static void Run()
    {
        try
        {
            using var stream = typeof(App).Assembly.GetManifestResourceStream("MainWindow.xaml")
                ?? throw new InvalidOperationException("recurso MainWindow.xaml não embutido");
            var xaml = new StreamReader(stream).ReadToEnd();
            xaml = Regex.Replace(xaml, "\\s(Click|DragOver|Drop|SelectionChanged|Toggled|Loaded)=\"[^\"]*\"", "");
            xaml = Regex.Replace(xaml, "\\s(x:Class|Title)=\"[^\"]*\"", "");
            xaml = Regex.Replace(xaml, "<Window\\b", "<Grid").Replace("</Window>", "</Grid>");
            XamlReader.Load(xaml);
            Program.Report(null, "XAML-SELFTEST OK");
        }
        catch (Exception ex)
        {
            Program.Report(ex, "XAML-SELFTEST");
        }
    }
}
