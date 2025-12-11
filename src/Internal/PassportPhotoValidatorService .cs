using Microsoft.ML.OnnxRuntime;
using PassportPhotoValidator.src.cls;
using PassportPhotoValidator.src.Public;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using System;
using System.Collections.Generic;
using System.Data;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.Internal
{
    internal class PassportPhotoValidatorService : IPhotoValidator
    {
        private readonly string _faceModelPath;
        private readonly checkValidation _chk;
        public PassportPhotoValidatorService(string? modelDir = null)
        {
            _chk = new checkValidation();
            _faceModelPath = Path.Combine(
                modelDir ?? AppContext.BaseDirectory,
                "HelperUtility",
                "version-RFB-640.onnx"
            );
        }

        public PhotoValidationResult Validate(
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
        )
        {
            var result = new PhotoValidationResult();

            try
            {
                string ext = Path.GetExtension(fileName).ToLowerInvariant();
                if (ext != ".jpg" && ext != ".jpeg")
                    result.Errors.Add("File must be in JPEG or JPG format.");


                if (CheckSize)
                {
                    long fileSizeKb = fileStream.Length / 1024;
                    if (fileSizeKb < MinFileSizeKb || fileSizeKb > MaxFileSizeKb)
                        result.Errors.Add($"File size must be between {MinFileSizeKb} KB and {MaxFileSizeKb} KB.");
                }

                using var image = Image.Load<Rgba32>(fileStream);

                if (CheckDimensions)
                {
                    double expectedWPx = RequiredWidthPx;
                    double expectedHPx = RequiredHeightPx;
                    double actualWPx = image.Width;
                    double actualHPx = image.Height;

                    double tolerance = 2; // pixels

                    if (Math.Abs(expectedWPx - actualWPx) > tolerance || Math.Abs(expectedHPx - actualHPx) > tolerance)
                    {
                        result.Errors.Add($"Image must be approximately {expectedWPx}×{expectedHPx} pixels " +
                                          $"(±{tolerance}px). Current: {actualWPx}×{actualHPx} pixels.");
                    }
                }
                if (CheckBackground)
                {
                    if (!_chk.IsBackgroundLight(image))
                        result.Errors.Add("Background must be plain white or light-colored.");
                }

                if (CheckFacePosition)
                {

                    try
                    {

                        var detectFaceCls = _chk.DetectFaces(image, _faceModelPath);
                        if(!string.IsNullOrEmpty(detectFaceCls.ErrorMsg))
                            result.Errors.Add(detectFaceCls.ErrorMsg);
                        var faceRects = detectFaceCls.LstRes;
                        if (faceRects.Count == 0)
                            result.Errors.Add("No face detected in the image.");
                        else if (faceRects.Count > 1)
                            result.Errors.Add("Multiple faces detected. Only one person is allowed.");
                        else
                        {
                            var face = faceRects[0];
                            if (CheckFacePositionIsCenter)
                            {

                                // Center check
                                var imgCenterX = image.Width / 2;
                                var imgCenterY = image.Height / 2;
                                var faceCenterX = face.X + face.Width / 2;
                                var faceCenterY = face.Y + face.Height / 2;

                                double offsetX = Math.Abs(imgCenterX - faceCenterX) / (double)image.Width;
                                double offsetY = Math.Abs(imgCenterY - faceCenterY) / (double)image.Height;
                                if (offsetX > CheckFacePositionIsCenterOffsetXY || offsetY > CheckFacePositionIsCenterOffsetXY)
                                    result.Errors.Add("Face must be centered in the photo.");
                            }
                            if (CheckFacePositionIsOccupyHeight)
                            {
                                // Size proportion check
                                double faceArea = face.Width * face.Height;
                                double imageArea = image.Width * image.Height;
                                double ratio = faceArea / imageArea;

                                if (ratio < 0.15 || ratio > 0.45)
                                    result.Errors.Add("Face must occupy around 25–40% of the image height.");
                            }

                        }
                    }
                    catch(Exception ex)
                    {
                        result.Errors.Add(ex.Message);
                        SafeLogger.Log(ex);
                    }
                }
                //  Additional Quality Checks

                if (CheckSharpness)
                {
                    var sharpness = _chk.ComputeSharpness(image);
                    if (sharpness < 25)
                        result.Errors.Add("Image appears blurry — ensure it’s in focus.");
                }

                if (CheckBrightness)
                {
                    var brightness = _chk.ComputeBrightness(image);
                    if (brightness < 120 || brightness > 230)
                        result.Errors.Add("Lighting uneven — adjust brightness.");
                }

                if (CheckContrast)
                {
                    var contrast = _chk.ComputeContrast(image);
                    if (contrast < 20)
                        result.Errors.Add("Low contrast — photo looks flat.");
                }

                if (CheckNoise)
                {
                    var noise = _chk.ComputeNoise(image);
                    if (noise > 15)
                        result.Errors.Add("Photo is too noisy or grainy.");
                }

                if (CheckExposure)
                {
                    double variance = _chk.ComputeExposureUniformity(image);
                    double normalized = Math.Min(1.0, variance / 100.0);

                    if (normalized > 0.4)
                        result.Errors.Add("Uneven lighting or shadows detected.");
                }

                if (CheckColorBalance)
                {
                    var (r, g, b) = _chk.ComputeColorBalance(image);
                    double rg = r / g;
                    double rb = r / b;
                    if (rg < 0.8 || rg > 1.2 || rb < 0.8 || rb > 1.2)
                        result.Errors.Add("Color balance off — unnatural tint detected.");
                }

                if (CheckCompressionQuality)
                {
                    var quality = _chk.EstimateCompressionQuality(fileStream, image.Width, image.Height);
                    if (quality < 0.5)
                        result.Errors.Add("JPEG compression too high — reduce compression quality.");
                }

                if (!result.Errors.Any())
                    result.IsValid = true;
            }
            catch (Exception ex)
            {
                result.Errors.Add($"Validation error: {ex.Message}");
                result.IsValid = false;
            }

            return result;
        }
        
    }
}
