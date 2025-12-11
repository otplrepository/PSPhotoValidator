using SixLabors.ImageSharp;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace PassportPhotoValidator.src.cls
{
    public class DetectFaceCls
    {
        public List<Rectangle> LstRes { get; set; } = new List<Rectangle>();
        public string ErrorMsg { get; set; }
    }


}
