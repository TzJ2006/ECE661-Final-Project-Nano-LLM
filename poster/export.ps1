# Export poster.pptx to poster.pdf and poster.png with the installed PowerPoint.
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Open("$dir\poster.pptx", $true, $false, $false)  # read-only, no window
$pres.SaveAs("$dir\poster.pdf", 32)                                         # 32 = ppSaveAsPDF
$pres.Slides[1].Export("$dir\poster.png", "PNG", 4000, 2250)
$pres.Close(); $ppt.Quit()
