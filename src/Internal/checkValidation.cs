using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PassportPhotoValidator.src.cls;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;


namespace PassportPhotoValidator.src.Internal
{
    internal class checkValidation
    {

        public bool IsBackgroundLight(Image<Rgba32> image)
        {
            double avgR = 0, avgG = 0, avgB = 0;
            int sampleCount = 0;
            int margin = 20;

            for (int y = margin; y < image.Height - margin; y += 10)
            {
                for (int x = margin; x < image.Width - margin; x += 10)
                {
                    // Sample only near edges (background area)
                    if (x < 100 || x > image.Width - 100 || y < 100 || y > image.Height - 100)
                    {
                        var pixel = image[x, y];
                        avgR += pixel.R;
                        avgG += pixel.G;
                        avgB += pixel.B;
                        sampleCount++;
                    }
                }
            }

            avgR /= sampleCount;
            avgG /= sampleCount;
            avgB /= sampleCount;

            // Use brightness instead of pure RGB
            double brightness = 0.2126 * avgR + 0.7152 * avgG + 0.0722 * avgB;
            return brightness > 130;
        }


        public DetectFaceCls DetectFaces(Image<Rgba32> image, string _faceModelPath)
        {
            DetectFaceCls cls = new DetectFaceCls();

            try
            {
                if (!File.Exists(_faceModelPath))
                {
                    cls.ErrorMsg = "Model file not found: " + _faceModelPath;
                    return cls;
                }

                // IMPORTANT: Avoid ONNX "native crash"
                try
                {
                    Environment.SetEnvironmentVariable("OMP_NUM_THREADS", "1");
                    Environment.SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE");
                }
                catch (Exception ex) { SafeLogger.Log(ex); }

                //var options = new SessionOptions();
                //options.AppendExecutionProvider_CPU();

                //InferenceSession session;

                try
                {
                    //session = new InferenceSession(_faceModelPath, options);

                    var session = new InferenceSession(_faceModelPath, new SessionOptions()
                    {
                        EnableCpuMemArena = true,
                        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                    });

               

                using (session)
                {
                    // your inference logic here inside TRY
                    try
                    {
                        const int inputWidth = 640;
                        const int inputHeight = 480;

                        var resized = image.Clone(x => x.Resize(inputWidth, inputHeight));

                        var inputTensor = new DenseTensor<float>(new[] { 1, 3, inputHeight, inputWidth });
                        for (int y = 0; y < inputHeight; y++)
                        {
                            for (int x = 0; x < inputWidth; x++)
                            {
                                var pixel = resized[x, y];
                                inputTensor[0, 0, y, x] = pixel.B / 255f;
                                inputTensor[0, 1, y, x] = pixel.G / 255f;
                                inputTensor[0, 2, y, x] = pixel.R / 255f;
                            }
                        }

                        var inputs = new[] {
                    NamedOnnxValue.CreateFromTensor("input", inputTensor)
                };

                        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results;

                        try
                        {
                            results = session.Run(inputs);
                        }
                        catch (Exception ex)
                        {
                            cls.ErrorMsg = "ONNX inference failed: " + ex.Message;
                            SafeLogger.Log(ex);
                            return cls;
                        }

                        var scores = results.First(r => r.Name == "scores").AsTensor<float>().ToArray();
                        var boxes = results.First(r => r.Name == "boxes").AsTensor<float>().ToArray();

                        int numAnchors = scores.Length / 2;

                        var candidates = new List<(Rectangle Rect, float Score)>();

                        for (int i = 0; i < numAnchors; i++)
                        {
                            float score = scores[i * 2 + 1];

                            if (score > 0.7f)
                            {
                                float x1 = boxes[i * 4 + 0] * image.Width;
                                float y1 = boxes[i * 4 + 1] * image.Height;
                                float x2 = boxes[i * 4 + 2] * image.Width;
                                float y2 = boxes[i * 4 + 3] * image.Height;

                                var rect = new Rectangle((int)x1, (int)y1, (int)(x2 - x1), (int)(y2 - y1));

                                candidates.Add((rect, score));
                            }
                        }

                        cls.LstRes.AddRange(Nms(candidates, 0.3f));
                    }
                    catch (Exception ex)
                    {
                        cls.ErrorMsg = "Face detection pipeline error: " + ex.ToString();
                        SafeLogger.Log(ex);
                        return cls;
                    }
                }
                }
                catch (Exception ex)
                {
                    cls.ErrorMsg = "ONNX model load failed: " + ex.Message;
                    SafeLogger.Log(ex);
                    return cls;
                }
            }
            catch (Exception ex)
            {
                cls.ErrorMsg = "Critical DLL error: " + ex.ToString();
                SafeLogger.Log(ex);
            }

            return cls;
        }


        // --- NMS Helper ---
        public static List<Rectangle> Nms(List<(Rectangle Rect, float Score)> boxes, float iouThreshold)
        {
            var results = new List<Rectangle>();
            var sorted = boxes.OrderByDescending(b => b.Score).ToList();

            while (sorted.Any())
            {
                var best = sorted[0];
                results.Add(best.Rect);
                sorted.RemoveAt(0);

                sorted = sorted
                    .Where(b => IoU(best.Rect, b.Rect) < iouThreshold)
                    .ToList();
            }

            return results;
        }

        // --- IoU Helper ---
        public static float IoU(Rectangle a, Rectangle b)
        {
            int x1 = Math.Max(a.Left, b.Left);
            int y1 = Math.Max(a.Top, b.Top);
            int x2 = Math.Min(a.Right, b.Right);
            int y2 = Math.Min(a.Bottom, b.Bottom);

            int interArea = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
            int unionArea = a.Width * a.Height + b.Width * b.Height - interArea;

            return unionArea > 0 ? (float)interArea / unionArea : 0;
        }

        // --- 1️⃣ Sharpness (Focus) ---
        public double ComputeSharpness(Image<Rgba32> image)
        {
            // Simple Laplacian-based sharpness estimate
            double variance = 0;
            int count = 0;

            image.ProcessPixelRows(accessor =>
            {
                for (int y = 1; y < accessor.Height - 1; y++)
                {
                    var rowPrev = accessor.GetRowSpan(y - 1);
                    var rowCurr = accessor.GetRowSpan(y);
                    var rowNext = accessor.GetRowSpan(y + 1);

                    for (int x = 1; x < accessor.Width - 1; x++)
                    {
                        double gx = rowPrev[x - 1].R + 2 * rowCurr[x - 1].R + rowNext[x - 1].R -
                                    (rowPrev[x + 1].R + 2 * rowCurr[x + 1].R + rowNext[x + 1].R);
                        double gy = rowPrev[x - 1].R + 2 * rowPrev[x].R + rowPrev[x + 1].R -
                                    (rowNext[x - 1].R + 2 * rowNext[x].R + rowNext[x + 1].R);
                        variance += gx * gx + gy * gy;
                        count++;
                    }
                }
            });

            return Math.Sqrt(variance / Math.Max(1, count));
        }


        // --- 2️⃣ Brightness ---
        public double ComputeBrightness(Image<Rgba32> image)
        {
            double total = 0;
            long count = 0;
            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    for (int x = 0; x < row.Length; x++)
                    {
                        total += (row[x].R + row[x].G + row[x].B) / 3.0;
                        count++;
                    }
                }
            });
            return total / count;
        }


        // --- 3️⃣ Contrast ---
        public double ComputeContrast(Image<Rgba32> image)
        {
            double sum = 0;
            double sumSq = 0;
            long count = 0;

            // Loop over pixels (safe for all versions)
            for (int y = 0; y < image.Height; y += 2) // sample every 2nd row
            {
                for (int x = 0; x < image.Width; x += 2)
                {
                    Rgba32 pixel = image[x, y];
                    double gray = (pixel.R + pixel.G + pixel.B) / 3.0;
                    sum += gray;
                    sumSq += gray * gray;
                    count++;
                }
            }

            if (count == 0)
                return 0;

            double mean = sum / count;
            double variance = sumSq / count - mean * mean;
            return Math.Sqrt(Math.Max(variance, 0)); // standard deviation = contrast
        }


        // --- 4️⃣ Noise ---
        public double ComputeNoise(Image<Rgba32> image)
        {
            double totalDiff = 0;
            long count = 0;

            image.ProcessPixelRows(accessor =>
            {
                for (int y = 1; y < accessor.Height - 1; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    var prev = accessor.GetRowSpan(y - 1);
                    for (int x = 1; x < row.Length - 1; x++)
                    {
                        double center = (row[x].R + row[x].G + row[x].B) / 3.0;
                        double neighborAvg = (row[x - 1].R + prev[x].R + row[x + 1].R) / 3.0;
                        totalDiff += Math.Abs(center - neighborAvg);
                        count++;
                    }
                }
            });

            return totalDiff / count;
        }


        // --- 5️⃣ Exposure (Lighting Uniformity) ---
        public double ComputeExposureUniformity(Image<Rgba32> image)
        {
            const int zones = 4;
            double[] zoneBrightness = new double[zones * zones];
            int index = 0;

            int zoneW = Math.Max(1, image.Width / zones);
            int zoneH = Math.Max(1, image.Height / zones);

            // Slight blur to suppress pixel-level noise
            using var blurred = image.Clone(ctx => ctx.GaussianBlur(0.8f));

            blurred.ProcessPixelRows(accessor =>
            {
                for (int zy = 0; zy < zones; zy++)
                {
                    for (int zx = 0; zx < zones; zx++)
                    {
                        double sum = 0;
                        long count = 0;

                        int startY = zy * zoneH;
                        int endY = Math.Min((zy + 1) * zoneH, accessor.Height);

                        for (int y = startY; y < endY; y += 2)
                        {
                            var row = accessor.GetRowSpan(y);
                            int startX = zx * zoneW;
                            int endX = Math.Min((zx + 1) * zoneW, row.Length);

                            for (int x = startX; x < endX; x += 2)
                            {
                                // Use perceptual brightness (ITU BT.709) instead of simple average
                                var px = row[x];
                                double brightness = 0.2126 * px.R + 0.7152 * px.G + 0.0722 * px.B;
                                sum += brightness;
                                count++;
                            }
                        }

                        zoneBrightness[index++] = count > 0 ? sum / count : 0;
                    }
                }
            });

            double mean = zoneBrightness.Average();
            double variance = zoneBrightness.Average(v => Math.Pow(v - mean, 2));

            // Return standard deviation as non-uniformity metric (lower = more uniform)
            return Math.Sqrt(variance);
        }


        // --- 6️⃣ Color Balance ---
        public (double R, double G, double B) ComputeColorBalance(Image<Rgba32> image)
        {
            double sumR = 0, sumG = 0, sumB = 0;
            long count = 0;

            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    for (int x = 0; x < row.Length; x++)
                    {
                        sumR += row[x].R;
                        sumG += row[x].G;
                        sumB += row[x].B;
                        count++;
                    }
                }
            });

            return (sumR / count, sumG / count, sumB / count);
        }



        public double EstimateCompressionQuality(Stream fileStream, int width, int height)
        {
            fileStream.Position = 0;
            byte[] data = new byte[fileStream.Length];
            fileStream.Read(data, 0, data.Length);

            // Simple bytes per pixel
            double bytesPerPixel = (double)data.Length / (width * height);

            // Adjust for expected JPEG entropy behavior
            // (Lower bound ~0.12 for poor compression, upper bound ~1.2 for very high quality)
            const double minBpp = 0.05;
            const double maxBpp = 0.7;

            // Clamp and smooth normalization
            double normalized = (bytesPerPixel - minBpp) / (maxBpp - minBpp);
            normalized = Math.Clamp(normalized, 0.0, 1.0);

            // Optional: bias slightly to make it stricter
            return Math.Pow(normalized, 0.8); // smoother curve
        }
    }
}
