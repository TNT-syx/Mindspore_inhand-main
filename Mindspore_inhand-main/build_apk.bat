@echo off
chcp 65001 >nul
cd /d "d:\HuJun\0615-1\Mindspore_inhand-main"

echo ========================================
echo   MindSpore_inhand APK 构建工具
echo ========================================
echo.

REM ====== 检查 Java ======
echo [检查] Java 环境...
java -version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [错误] 未找到 Java，请先安装 JDK 8 或 11
    echo        下载: https://adoptium.net/download/
    echo        然后设置 JAVA_HOME 环境变量
    goto :END
)
for /f "tokens=3" %%i in ('java -version 2^>^&1 ^| findstr /i "version"') do echo [通过] Java %%i

REM ====== 检查 Android SDK ======
echo [检查] Android SDK...
if not defined ANDROID_HOME (
    if exist "%LOCALAPPDATA%\Android\Sdk" (
        set ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk
        echo [设置] ANDROID_HOME = %ANDROID_HOME%
    ) else (
        echo [警告] ANDROID_HOME 未设置，尝试自动检测...
    )
)

REM ====== 检查 gradlew ======
echo [检查] Gradle Wrapper...
if not exist "gradlew.bat" (
    echo [错误] 未找到 gradlew.bat，请在项目根目录运行此脚本
    goto :END
)
echo [通过] gradlew.bat 就绪

echo.
echo ========================================
echo   开始编译...
echo ========================================
echo.

REM ====== 清理旧构建 ======
echo [步骤 1/3] 清理旧构建产物...
call gradlew.bat clean --no-daemon
if %ERRORLEVEL% NEQ 0 (
    echo [警告] clean 失败，尝试继续编译...
)

REM ====== 编译 APK ======
echo.
echo [步骤 2/3] 编译 Debug APK（可能需要 5-15 分钟）...
call gradlew.bat assembleDebug --no-daemon
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [失败] 编译出错，常见解决方法：
    echo   1. 确认 JDK 版本为 8 或 11（当前:）
    java -version 2>&1 | findstr /i "version"
    echo   2. 确认 Android SDK Platform 30 已安装
    echo   3. 确认 settings.gradle 中所有模块完整
    echo   4. 如果模型下载失败，可注释相应 download.gradle
    goto :END
)

REM ====== 检查产物 ======
echo.
echo [步骤 3/3] 检查产物...
set APK_PATH=app\build\outputs\apk\debug\app-debug.apk
if exist "%APK_PATH%" (
    for %%A in ("%APK_PATH%") do set APK_SIZE=%%~zA
    set /a APK_MB=%APK_SIZE%/1048576
    echo.
    echo ========================================
    echo   ✅ 编译成功！
    echo ========================================
    echo   APK 路径: %cd%\%APK_PATH%
    echo   文件大小: %APK_MB% MB
    echo.
    echo   安装到手机：
    echo   adb install -r %APK_PATH%
    echo ========================================
) else (
    echo [失败] 未找到 APK 产物，请检查编译日志
)

:END
echo.
pause
