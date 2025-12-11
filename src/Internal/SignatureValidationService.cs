using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PassportPhotoValidator.src.Public;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.Internal
{
    internal class SignatureValidationService
    {
    }
    public SignValidationResult DetectSignature(Image<Rgba32> image, string modelPath)
        {
            SignValidationResult result = new SignValidationResult();

            try
            {
                if (!File.Exists(modelPath))
                {
                    result.Errors.Add("Signature model not found: " + modelPath);
                    return result;
                }

                // Avoid ONNX crash
                Environment.SetEnvironmentVariable("OMP_NUM_THREADS", "1");
                Environment.SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE");

                var options = new SessionOptions();
                options.AppendExecutionProvider_CPU();

                InferenceSession session;
                try
                {
                    session = new InferenceSession(modelPath, options);
                }
                catch (Exception ex)
                {
                    result.Errors.Add("Signature ONNX load error: " + ex.Message);
                    return result;
                }

                using (session)
                {
                    const int W = 640;
                    const int H = 320;

                    var resized = image.Clone(x => x.Resize(W, H));

                    var inputTensor = new DenseTensor<float>(new[] { 1, 3, H, W });

                    for (int y = 0; y < H; y++)
                    {
                        for (int x = 0; x < W; x++)
                        {
                            var p = resized[x, y];
                            inputTensor[0, 0, y, x] = p.R / 255f;
                            inputTensor[0, 1, y, x] = p.G / 255f;
                            inputTensor[0, 2, y, x] = p.B / 255f;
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
                        result.Errors.Add("Signature inference failed: " + ex.Message);
                        return result;
                    }

                    float[] scores = results.First(r => r.Name == "scores").AsTensor<float>().ToArray();
                    float[] boxes = results.First(r => r.Name == "boxes").AsTensor<float>().ToArray();

                    int cnt = scores.Length / 2;

                    List<(Rectangle Rect, float Score)> candidates = new();

                    for (int i = 0; i < cnt; i++)
                    {
                        float score = scores[i * 2 + 1];
                        if (score > 0.75f)
                        {
                            float x1 = boxes[i * 4 + 0] * image.Width;
                            float y1 = boxes[i * 4 + 1] * image.Height;
                            float x2 = boxes[i * 4 + 2] * image.Width;
                            float y2 = boxes[i * 4 + 3] * image.Height;

                            Rectangle rect = new Rectangle(
                                (int)x1, (int)y1,
                                (int)(x2 - x1),
                                (int)(y2 - y1)
                            );

                            candidates.Add((rect, score));
                        }
                    }

                    // Apply NMS
                    cls.LstRes.AddRange(Nms(candidates, 0.3f));

                    // ⭐ HANDWRITTEN VALIDATION
                    foreach (var item in cls.LstRes.ToList())
                    {
                        bool isReal = IsHandwrittenSignature(image, item.Rect);

                        if (!isReal)
                        {
                            cls.LstRes.Remove(item);
                            cls.ErrorMsg = "Rejected: Printed signature detected.";
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                cls.ErrorMsg = "Signature DLL error: " + ex.ToString();
            }

            return cls;
        }

    }
