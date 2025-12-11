using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.Public
{
    public interface IPhotoValidator
    {
        /// <summary>
        /// Validates the given photo stream.
        /// </summary>
        /// <param name="fileStream">The image stream.</param>
        /// <param name="fileName">The image file name.</param>
        /// <returns>A validation result object or message string.</returns>
        PhotoValidationResult Validate(
            Stream fileStream,
            string fileName,
            int RequiredWidthPx = 413,
            int RequiredHeightPx = 531,
            int MinFileSizeKb = 10,
            int MaxFileSizeKb = 200,
            bool CheckSize = false,
            bool CheckDimensions = false,            
            bool CheckBackground = false,
            bool CheckFacePosition = false,
            bool CheckFacePositionIsCenter = false,
            double CheckFacePositionIsCenterOffsetXY = 0.15,
            bool CheckFacePositionIsOccupyHeight = false,
            bool CheckSharpness = false,
            bool CheckBrightness = false,
            bool CheckContrast = false,
            bool CheckNoise = false,
            bool CheckExposure = false,
            bool CheckColorBalance = false,
            bool CheckCompressionQuality = false
        );
    }

    /// <summary>
    /// Represents the validation outcome.
    /// </summary>
    public class PhotoValidationResult
    {
        public bool IsValid { get; set; }
        public List<string> Errors { get; set; } = new();
    }

    public class SignValidationResult
    {
        public bool IsValid { get; set; }
        public List<string> Errors { get; set; } = new();
    }

}
