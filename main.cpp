#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <random>
#include <cstring>
#include <sstream>

bool fileExists(const std::string& filename) {
    std::ifstream file(filename);
    return file.good();
}

bool createDirectory(const std::string& dirname) {
#ifdef _WIN32
    return system(("mkdir " + dirname + " 2>nul").c_str()) == 0;
#else
    return system(("mkdir -p " + dirname + " 2>/dev/null").c_str()) == 0;
#endif
}

std::string getFileName(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return path;
    return path.substr(pos + 1);
}

std::string getFileStem(const std::string& path) {
    std::string name = getFileName(path);
    size_t dot = name.find_last_of('.');
    if (dot == std::string::npos) return name;
    return name.substr(0, dot);
}

class PGMImage {
private:
    int width, height, maxVal;
    std::vector<unsigned char> data;

public:
    PGMImage() : width(0), height(0), maxVal(255) {}
    
    bool load(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) return false;
        
        std::string magic;
        file >> magic;
        if (magic != "P2" && magic != "P5") return false;
        
        char c;
        while (file.get(c)) {
            if (c == '#') {
                while (file.get(c) && c != '\n');
            } else if (!isspace(c)) {
                file.putback(c);
                break;
            }
        }
        
        file >> width >> height >> maxVal;
        file.get();
        
        data.resize(width * height);
        
        if (magic == "P2") {
            for (int i = 0; i < width * height; ++i) {
                int pixel;
                file >> pixel;
                data[i] = static_cast<unsigned char>(pixel);
            }
        } else {
            file.read(reinterpret_cast<char*>(data.data()), width * height);
        }
        
        file.close();
        return true;
    }
    
    bool save(const std::string& filename) const {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) return false;
        
        file << "P5\n" << width << " " << height << "\n" << maxVal << "\n";
        file.write(reinterpret_cast<const char*>(data.data()), width * height);
        
        file.close();
        return true;
    }
    
    void addNoise(float noiseLevel) {
        if (noiseLevel <= 0) return;
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        
        for (int i = 0; i < width * height; ++i) {
            float r = dis(gen);
            if (r < noiseLevel / 2) {
                data[i] = 0;
            } else if (r < noiseLevel) {
                data[i] = maxVal;
            }
        }
    }
    
    void applyMedianFilter(int kernelSize) {
        if (kernelSize % 2 == 0 || kernelSize < 1) return;
        
        std::vector<unsigned char> result(data.size());
        int offset = kernelSize / 2;
        std::vector<unsigned char> window(kernelSize * kernelSize);
        
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int count = 0;
                
                for (int ky = -offset; ky <= offset; ++ky) {
                    for (int kx = -offset; kx <= offset; ++kx) {
                        int px = x + kx;
                        int py = y + ky;
                        
                        if (px >= 0 && px < width && py >= 0 && py < height) {
                            window[count++] = data[py * width + px];
                        }
                    }
                }
                
                std::sort(window.begin(), window.begin() + count);
                result[y * width + x] = window[count / 2];
            }
        }
        
        data = std::move(result);
    }
    
    double calculatePSNR(const PGMImage& original) const {
        if (width != original.width || height != original.height) return 0.0;
        
        double mse = 0.0;
        for (int i = 0; i < width * height; ++i) {
            int diff = static_cast<int>(data[i]) - static_cast<int>(original.data[i]);
            mse += diff * diff;
        }
        mse /= (width * height);
        
        if (mse == 0.0) return 100.0;
        return 20.0 * log10(255.0 / sqrt(mse));
    }
    
    double calculateSSIM(const PGMImage& original) const {
        if (width != original.width || height != original.height) return 0.0;
        
        const double C1 = 6.5025;
        const double C2 = 58.5225;
        
        double mu_x = 0, mu_y = 0;
        for (int i = 0; i < width * height; ++i) {
            mu_x += data[i];
            mu_y += original.data[i];
        }
        mu_x /= (width * height);
        mu_y /= (width * height);
        
        double sigma_x = 0, sigma_y = 0, sigma_xy = 0;
        for (int i = 0; i < width * height; ++i) {
            double diff_x = data[i] - mu_x;
            double diff_y = original.data[i] - mu_y;
            sigma_x += diff_x * diff_x;
            sigma_y += diff_y * diff_y;
            sigma_xy += diff_x * diff_y;
        }
        
        sigma_x /= (width * height - 1);
        sigma_y /= (width * height - 1);
        sigma_xy /= (width * height - 1);
        
        double numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2);
        double denominator = (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2);
        
        return numerator / denominator;
    }
    
    PGMImage clone() const {
        PGMImage copy;
        copy.width = width;
        copy.height = height;
        copy.maxVal = maxVal;
        copy.data = data;
        return copy;
    }
    
    int getWidth() const { return width; }
    int getHeight() const { return height; }
};

struct TestResult {
    std::string imageName;
    float noiseLevel;
    int filterSize;
    double psnr;
    double ssim;
};

void saveResultsToCSV(const std::vector<TestResult>& results, const std::string& filename) {
    std::ofstream csv(filename);
    if (!csv.is_open()) return;
    
    csv << "Image,NoiseLevel(%),FilterSize,PSNR(dB),SSIM\n";
    
    for (const auto& result : results) {
        csv << result.imageName << ","
            << result.noiseLevel * 100 << ","
            << result.filterSize << ","
            << result.psnr << ","
            << result.ssim << "\n";
    }
    
    csv.close();
}

int main() {
    std::string outputDir = "denoised_results";
    std::string csvFile = "denoising_results.csv";
    
    if (!createDirectory(outputDir)) {
        std::cout << "Warning: Cannot create output directory" << std::endl;
    }
    
    std::vector<std::string> testImages = {
        "image1.pgm",
        "image2.pgm",
        "image3.pgm",
        "image4.pgm",
        "image5.pgm"
    };
    
    std::vector<std::string> availableImages;
    for (const auto& img : testImages) {
        if (fileExists(img)) {
            availableImages.push_back(img);
        } else {
            std::cout << "Warning: Image not found - " << img << std::endl;
        }
    }
    
    if (availableImages.size() < 5) {
        std::cout << "Error: Need at least 5 PGM images" << std::endl;
        return 1;
    }
    
    std::cout << "==============================================" << std::endl;
    std::cout << "Image Denoising Test Program" << std::endl;
    std::cout << "Processing " << availableImages.size() << " images" << std::endl;
    std::cout << "==============================================" << std::endl;
    
    std::vector<TestResult> allResults;
    std::vector<float> noiseLevels = {0.05f, 0.10f, 0.20f};
    std::vector<int> filterSizes = {3, 5, 7};
    
    for (const auto& imagePath : availableImages) {
        PGMImage original;
        if (!original.load(imagePath)) {
            std::cout << "Failed to load: " << imagePath << std::endl;
            continue;
        }
        
        std::string stem = getFileStem(imagePath);
        std::cout << "\nProcessing: " << stem << ".pgm" << std::endl;
        std::cout << "Size: " << original.getWidth() << "x" << original.getHeight() << std::endl;
        
        for (float noiseLevel : noiseLevels) {
            PGMImage noisy = original.clone();
            noisy.addNoise(noiseLevel);
            
            std::string noisyName = outputDir + "/" + stem + "_noisy_" + 
                                  std::to_string(int(noiseLevel * 100)) + ".pgm";
            noisy.save(noisyName);
            
            for (int filterSize : filterSizes) {
                PGMImage denoised = noisy.clone();
                denoised.applyMedianFilter(filterSize);
                
                std::string denoisedName = outputDir + "/" + stem + "_denoised_noise" + 
                                         std::to_string(int(noiseLevel * 100)) + 
                                         "_filter" + std::to_string(filterSize) + ".pgm";
                denoised.save(denoisedName);
                
                double psnr = denoised.calculatePSNR(original);
                double ssim = denoised.calculateSSIM(original);
                
                TestResult result;
                result.imageName = stem;
                result.noiseLevel = noiseLevel;
                result.filterSize = filterSize;
                result.psnr = psnr;
                result.ssim = ssim;
                allResults.push_back(result);
                
                std::cout << "  Noise " << (noiseLevel * 100) << "%, Filter " 
                         << filterSize << "x" << filterSize 
                         << " - PSNR: " << psnr << " dB, SSIM: " << ssim << std::endl;
            }
        }
    }
    
    saveResultsToCSV(allResults, csvFile);
    
    std::cout << "\n==============================================" << std::endl;
    std::cout << "Testing completed!" << std::endl;
    std::cout << "Results saved to: " << csvFile << std::endl;
    std::cout << "Filtered images saved in: " << outputDir << std::endl;
    std::cout << "==============================================" << std::endl;
    
    return 0;
}