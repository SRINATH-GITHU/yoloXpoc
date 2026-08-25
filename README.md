On Windows Command Prompt (cmd.exe), the wget utility is not installed by default. You can download the file using native Windows commands or alternative tools:

Option 1: Use PowerShell via Command Prompt
Run curl.exe (which is included in Windows 10/11) to download the file directly:

DOS
curl -L -o yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
Option 2: Use PowerShell Directly
If you switch to a PowerShell prompt, run:

PowerShell
Invoke-WebRequest -Uri "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx" -OutFile "yolox_s.onnx"
Option 3: Download via Browser
Paste the link [https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) into your browser address bar and move the downloaded yolox_s.onnx file into your C:\Users\chand\Desktop\projects\agent-monitoring folder.