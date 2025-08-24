# 📱 Mobile Integration Guide - YOLOv8 Dog Breed Classification

Este guia fornece exemplos práticos de integração dos modelos exportados em aplicações iOS e Android.

## 🍎 iOS Integration (CoreML)

### Pré-requisitos
- Xcode 12+
- iOS 13+
- Modelo CoreML exportado (`best.mlmodel`)

### 1. Adicionando o Modelo ao Projeto

```swift
// 1. Arraste o arquivo best.mlmodel para o Xcode
// 2. O Xcode gerará automaticamente a classe DogBreedClassifier

import CoreML
import Vision
import UIKit

class DogBreedClassifier {
    private var model: VNCoreMLModel?
    
    init() {
        setupModel()
    }
    
    private func setupModel() {
        guard let modelURL = Bundle.main.url(forResource: "best", withExtension: "mlmodel"),
              let model = try? VNCoreMLModel(for: MLModel(contentsOf: modelURL)) else {
            print("Failed to load CoreML model")
            return
        }
        self.model = model
    }
}
```

### 2. Processamento de Imagem

```swift
extension DogBreedClassifier {
    func classifyImage(_ image: UIImage, completion: @escaping (String?, Float?) -> Void) {
        guard let model = self.model else {
            completion(nil, nil)
            return
        }
        
        guard let ciImage = CIImage(image: image) else {
            completion(nil, nil)
            return
        }
        
        let request = VNCoreMLRequest(model: model) { request, error in
            guard let results = request.results as? [VNClassificationObservation],
                  let topResult = results.first else {
                completion(nil, nil)
                return
            }
            
            DispatchQueue.main.async {
                // Remove prefixo do dataset e formata nome
                let breedName = self.formatBreedName(topResult.identifier)
                completion(breedName, topResult.confidence)
            }
        }
        
        // Configura tamanho de entrada (224x224)
        request.imageCropAndScaleOption = .centerCrop
        
        let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
        
        do {
            try handler.perform([request])
        } catch {
            print("Failed to perform classification: \(error)")
            completion(nil, nil)
        }
    }
    
    private func formatBreedName(_ identifier: String) -> String {
        // Remove prefixo n02xxxxx- e formata nome
        let cleaned = identifier.replacingOccurrences(of: #"^n\d+-"#, with: "", options: .regularExpression)
        return cleaned.replacingOccurrences(of: "_", with: " ").capitalized
    }
}
```

### 3. Uso na ViewController

```swift
class ViewController: UIViewController {
    @IBOutlet weak var imageView: UIImageView!
    @IBOutlet weak var resultLabel: UILabel!
    @IBOutlet weak var confidenceLabel: UILabel!
    
    private let classifier = DogBreedClassifier()
    
    @IBAction func selectImage(_ sender: UIButton) {
        let picker = UIImagePickerController()
        picker.delegate = self
        picker.sourceType = .photoLibrary
        present(picker, animated: true)
    }
}

extension ViewController: UIImagePickerControllerDelegate, UINavigationControllerDelegate {
    func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey : Any]) {
        
        picker.dismiss(animated: true)
        
        guard let image = info[.originalImage] as? UIImage else { return }
        
        imageView.image = image
        resultLabel.text = "Analyzing..."
        confidenceLabel.text = ""
        
        classifier.classifyImage(image) { [weak self] breed, confidence in
            guard let breed = breed, let confidence = confidence else {
                self?.resultLabel.text = "Classification failed"
                return
            }
            
            self?.resultLabel.text = "Breed: \(breed)"
            self?.confidenceLabel.text = "Confidence: \(Int(confidence * 100))%"
        }
    }
}
```

## 🤖 Android Integration

### Opção 1: ONNX Runtime

#### Dependências (build.gradle)

```kotlin
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.16.0'
    implementation 'org.tensorflow:tensorflow-lite:2.13.0' // Para preprocessamento
}
```

#### Classe de Classificação

```kotlin
import ai.onnxruntime.*
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import java.nio.FloatBuffer

class DogBreedClassifier(private val context: Context) {
    private var ortSession: OrtSession? = null
    private val inputName = "input"
    private val outputName = "output"
    
    init {
        loadModel()
    }
    
    private fun loadModel() {
        try {
            val ortEnvironment = OrtEnvironment.getEnvironment()
            val modelBytes = context.assets.open("best.onnx").readBytes()
            ortSession = ortEnvironment.createSession(modelBytes)
            
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
    
    fun classifyImage(bitmap: Bitmap): Pair<String, Float>? {
        return try {
            val input = preprocessImage(bitmap)
            val result = runInference(input)
            postprocessResult(result)
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }
    
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        // Redimensiona para 224x224
        val resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true)
        
        val buffer = FloatBuffer.allocate(3 * 224 * 224)
        
        // Converte para RGB e normaliza [0,1]
        for (y in 0 until 224) {
            for (x in 0 until 224) {
                val pixel = resized.getPixel(x, y)
                
                // RGB normalizado
                buffer.put(Color.red(pixel) / 255.0f)
                buffer.put(Color.green(pixel) / 255.0f) 
                buffer.put(Color.blue(pixel) / 255.0f)
            }
        }
        
        buffer.rewind()
        return buffer
    }
    
    private fun runInference(input: FloatBuffer): FloatArray {
        val ortEnvironment = OrtEnvironment.getEnvironment()
        
        val inputTensor = OnnxTensor.createTensor(
            ortEnvironment,
            input,
            longArrayOf(1, 3, 224, 224)
        )
        
        val results = ortSession?.run(mapOf(inputName to inputTensor))
        val output = results?.get(outputName)?.value as Array<FloatArray>
        
        inputTensor.close()
        results?.close()
        
        return output[0]
    }
    
    private fun postprocessResult(output: FloatArray): Pair<String, Float> {
        // Encontra índice com maior probabilidade
        val maxIndex = output.indices.maxByOrNull { output[it] } ?: 0
        val confidence = output[maxIndex]
        
        // Mapeia índice para nome da raça (carregue de assets/class_names.txt)
        val breedName = getBreedName(maxIndex)
        
        return Pair(breedName, confidence)
    }
    
    private fun getBreedName(index: Int): String {
        // Carregue nomes das classes de um arquivo de texto
        val classNames = context.assets.open("class_names.txt")
            .bufferedReader()
            .readLines()
        
        return if (index < classNames.size) {
            formatBreedName(classNames[index])
        } else {
            "Unknown"
        }
    }
    
    private fun formatBreedName(className: String): String {
        return className.replace("n\\d+-".toRegex(), "")
            .replace("_", " ")
            .split(" ")
            .joinToString(" ") { it.capitalize() }
    }
    
    fun close() {
        ortSession?.close()
    }
}
```

#### Uso na Activity

```kotlin
class MainActivity : AppCompatActivity() {
    private lateinit var classifier: DogBreedClassifier
    private lateinit var imageView: ImageView
    private lateinit var resultText: TextView
    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        classifier = DogBreedClassifier(this)
        imageView = findViewById(R.id.imageView)
        resultText = findViewById(R.id.resultText)
        
        findViewById<Button>(R.id.selectImageButton).setOnClickListener {
            selectImage()
        }
    }
    
    private fun selectImage() {
        val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
        startActivityForResult(intent, PICK_IMAGE_REQUEST)
    }
    
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        
        if (requestCode == PICK_IMAGE_REQUEST && resultCode == RESULT_OK) {
            data?.data?.let { uri ->
                val bitmap = MediaStore.Images.Media.getBitmap(contentResolver, uri)
                imageView.setImageBitmap(bitmap)
                
                // Executa classificação em background thread
                Thread {
                    val result = classifier.classifyImage(bitmap)
                    
                    runOnUiThread {
                        result?.let { (breed, confidence) ->
                            resultText.text = "Breed: $breed\nConfidence: ${(confidence * 100).toInt()}%"
                        } ?: run {
                            resultText.text = "Classification failed"
                        }
                    }
                }.start()
            }
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        classifier.close()
    }
    
    companion object {
        private const val PICK_IMAGE_REQUEST = 1
    }
}
```

### Opção 2: PyTorch Mobile

#### Dependências (build.gradle)

```kotlin
dependencies {
    implementation 'org.pytorch:pytorch_android:1.13.1'
    implementation 'org.pytorch:pytorch_android_torchvision:1.13.1'
}
```

#### Classe de Classificação

```kotlin
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.torchvision.TensorImageUtils

class DogBreedClassifierPyTorch(private val context: Context) {
    private var module: Module? = null
    
    // ImageNet normalization (ajuste se necessário)
    private val normMeanRGB = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val normStdRGB = floatArrayOf(0.229f, 0.224f, 0.225f)
    
    init {
        loadModel()
    }
    
    private fun loadModel() {
        try {
            module = Module.load(context.assets.open("best.torchscript"))
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
    
    fun classifyImage(bitmap: Bitmap): Pair<String, Float>? {
        return try {
            val resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true)
            
            val inputTensor = TensorImageUtils.bitmapToFloat32Tensor(
                resized, normMeanRGB, normStdRGB
            )
            
            val outputTensor = module?.forward(IValue.from(inputTensor))?.toTensor()
            val scores = outputTensor?.dataAsFloatArray
            
            scores?.let { processOutput(it) }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }
    
    private fun processOutput(scores: FloatArray): Pair<String, Float> {
        // Aplica softmax para obter probabilidades
        val probabilities = softmax(scores)
        
        val maxIndex = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0
        val confidence = probabilities[maxIndex]
        
        val breedName = getBreedName(maxIndex)
        return Pair(breedName, confidence)
    }
    
    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.maxOrNull() ?: 0f
        val exps = logits.map { exp(it - maxLogit) }
        val sumExps = exps.sum()
        
        return exps.map { (it / sumExps).toFloat() }.toFloatArray()
    }
    
    private fun getBreedName(index: Int): String {
        // Implementação similar ao ONNX
        val classNames = context.assets.open("class_names.txt")
            .bufferedReader()
            .readLines()
        
        return if (index < classNames.size) {
            formatBreedName(classNames[index])
        } else {
            "Unknown"
        }
    }
    
    private fun formatBreedName(className: String): String {
        return className.replace("n\\d+-".toRegex(), "")
            .replace("_", " ")
            .split(" ")
            .joinToString(" ") { it.capitalize() }
    }
}
```

## 📋 Arquivo de Classes (class_names.txt)

Crie um arquivo `assets/class_names.txt` com os nomes das classes:

```
n02085620-Chihuahua
n02085782-Japanese_spaniel
n02085936-Maltese_dog
n02086079-Pekinese
n02086240-Shih-Tzu
...
```

## 🎯 Dicas de Performance

### iOS
- Use `VNImageRequestHandler` para melhor performance
- Configure `imageCropAndScaleOption = .centerCrop`
- Execute em background queue para não bloquear UI

### Android
- Use threads separadas para inferência
- Considere usar GPU delegate (ONNX) ou Metal Performance Shaders
- Cache o modelo carregado em memória
- Implemente pool de objetos para buffers reutilizáveis

## 🔧 Debugging

### Verificação de Entrada
```python
# Script Python para verificar preprocessamento
import numpy as np
from PIL import Image

def preprocess_test_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    
    # Converte para array normalizado
    arr = np.array(img).astype(np.float32) / 255.0
    
    print(f"Shape: {arr.shape}")
    print(f"Min: {arr.min()}, Max: {arr.max()}")
    print(f"Mean: {arr.mean()}")
    
    return arr
```

### Comparação de Saídas
- Compare saídas entre Python e mobile
- Verifique se normalizações estão consistentes
- Teste com imagens conhecidas primeiro

## 📱 Otimizações Mobile

### Redução de Tamanho
- Use quantização INT8 para CoreML
- Use precisão FP16 quando possível
- Remova operações desnecessárias no export

### Performance
- Batch size = 1 para mobile
- Use Core ML ou NNAPI quando disponível
- Implemente cache de resultados para imagens similares

🚀 **Com essas implementações, você terá um app mobile completo de classificação de raças de cães!**
