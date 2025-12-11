using PassportPhotoValidator.src.Internal;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.Public
{
    public static class ValidatorFactory
    {
        /// <summary>
        /// Creates a new photo validator instance.
        /// </summary>
        /// <param name="modelDir">Optional model directory path (defaults to internal folder).</param>
        /// <returns>IPhotoValidator instance.</returns>
        public static IPhotoValidator Create(string? modelDir = null)
        {
            
            return new PassportPhotoValidatorService(modelDir);
        }
    }
}
