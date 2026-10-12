@echo off
REM bkan/run_sweep.bat - 离线跑批的入口（供 Windows 计划任务/双击启动）
REM 作用：脱离 CodeBuddy CLI 会话运行，会话关闭也不受影响。
REM 日志：bkan\output\_sweep\sweep.log （总索引）
REM       bkan\output\<variant>\<stage>.log （每个变体每个阶段）
"C:\Users\86138\.conda\envs\fpy_kan\python.exe" -u "F:\computer_science\machine_learning_fission_yield\bkan\src\run_sweep.py"
