using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.cls
{
    public static class SafeLogger
    {
        private static readonly object _locker = new object();
        private static string LogFilePath => Path.Combine(AppContext.BaseDirectory, "photoValidator.log");

        public static void Log(Exception ex)
        {
            try
            {
                lock (_locker)
                {
                    File.AppendAllText(LogFilePath,
                        $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} - {ex}\n");
                }
            }
            catch
            {
                // NEVER crash if logging fails
            }
        }

        public static void Log(string message)
        {
            try
            {
                lock (_locker)
                {
                    File.AppendAllText(LogFilePath,
                        $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} - {message}\n");
                }
            }
            catch { }
        }
    }
}
