$ErrorActionPreference = 'Stop'
if (-not [Environment]::UserInteractive) { exit 1 }
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$dialog = [System.Windows.Forms.OpenFileDialog]::new()
try {
    $dialog.Title = 'Select recordings to import into AskYourFootage'
    $dialog.Multiselect = $true
    $dialog.CheckFileExists = $true
    $dialog.CheckPathExists = $true
    $dialog.RestoreDirectory = $true
    $dialog.Filter = 'Video files|*.mp4;*.mkv;*.mov;*.webm;*.avi;*.m4v;*.ts;*.mts;*.m2ts;*.wmv|All files|*.*'
    $paths = @()
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $paths = @($dialog.FileNames)
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject $paths -Compress))
} finally {
    $dialog.Dispose()
}
