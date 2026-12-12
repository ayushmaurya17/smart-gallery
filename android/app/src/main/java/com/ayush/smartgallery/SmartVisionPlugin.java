package com.ayush.smartgallery;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.util.Base64;
import android.util.Log;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.label.ImageLabel;
import com.google.mlkit.vision.label.ImageLabeler;
import com.google.mlkit.vision.label.ImageLabeling;
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.TextRecognizer;
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions;
import com.google.mlkit.vision.text.latin.TextRecognizerOptions;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.AbstractMap;
import java.util.ArrayList;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

@CapacitorPlugin(name = "SmartVision")
public class SmartVisionPlugin extends Plugin {

    private static final String TAG = "SmartVisionPlugin";
    private static final int CLIP_INPUT_SIZE = 256;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private ImageLabeler labeler;
    private TextRecognizer latinRecognizer;
    private TextRecognizer devanagariRecognizer;

    private OrtEnvironment ortEnv;
    private OrtSession clipSession;
    private final Map<String, float[]> categoryEmbeddings = new HashMap<>();

    @Override
    public void load() {
        ImageLabelerOptions labelOptions = new ImageLabelerOptions.Builder()
                .setConfidenceThreshold(0.42f)
                .build();
        labeler = ImageLabeling.getClient(labelOptions);
        latinRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS);
        devanagariRecognizer = TextRecognition.getClient(
                new DevanagariTextRecognizerOptions.Builder().build()
        );

        executor.execute(() -> {
            try {
                loadCategoryEmbeddings();
                ortEnv = OrtEnvironment.getEnvironment();
                byte[] modelBytes = readAssetBytes("mobileclip_s0_image_int8.onnx");
                OrtSession.SessionOptions sessionOptions = new OrtSession.SessionOptions();
                sessionOptions.setIntraOpNumThreads(4);
                clipSession = ortEnv.createSession(modelBytes, sessionOptions);
                Log.i(TAG, "MobileCLIP2-S0 loaded successfully with " + categoryEmbeddings.size() + " categories.");
            } catch (Exception e) {
                Log.e(TAG, "Failed to load MobileCLIP2-S0: " + e.getMessage(), e);
            }
        });
    }

    private void loadCategoryEmbeddings() throws Exception {
        byte[] jsonBytes = readAssetBytes("category_embeddings.json");
        JSONObject root = new JSONObject(new String(jsonBytes, StandardCharsets.UTF_8));
        Iterator<String> keys = root.keys();
        while (keys.hasNext()) {
            String category = keys.next();
            JSONArray arr = root.getJSONArray(category);
            float[] vec = new float[arr.length()];
            for (int i = 0; i < arr.length(); i++) {
                vec[i] = (float) arr.getDouble(i);
            }
            categoryEmbeddings.put(category, vec);
        }
    }

    private byte[] readAssetBytes(String fileName) throws Exception {
        try (InputStream is = getContext().getAssets().open(fileName);
             ByteArrayOutputStream buffer = new ByteArrayOutputStream()) {
            byte[] chunk = new byte[16384];
            int n;
            while ((n = is.read(chunk)) != -1) {
                buffer.write(chunk, 0, n);
            }
            return buffer.toByteArray();
        }
    }

    @PluginMethod
    public void analyzeImage(PluginCall call) {
        String dataUrl = call.getString("dataUrl");
        String imageUri = call.getString("uri");

        if ((dataUrl == null || dataUrl.isEmpty()) && (imageUri == null || imageUri.isEmpty())) {
            call.reject("Missing dataUrl or uri");
            return;
        }

        executor.execute(() -> {
            Bitmap rawBitmap = null;
            Bitmap analysisBitmap = null;
            try {
                rawBitmap = decodeDownsampledBitmap(dataUrl, imageUri, 512);
                if (rawBitmap == null) {
                    call.reject("Unable to decode image bitmap");
                    return;
                }

                int origW = rawBitmap.getWidth();
                int origH = rawBitmap.getHeight();
                float aspect = (float) origH / Math.max(1, origW);

                if (aspect >= 1.65f && origH > 120) {
                    int topCrop = Math.round(origH * 0.06f);
                    int bottomCrop = Math.round(origH * 0.08f);
                    int croppedH = Math.max(40, origH - topCrop - bottomCrop);
                    analysisBitmap = Bitmap.createBitmap(rawBitmap, 0, topCrop, origW, croppedH);
                } else {
                    analysisBitmap = rawBitmap;
                }

                InputImage inputImage = InputImage.fromBitmap(analysisBitmap, 0);

                var labelsTask = labeler.process(inputImage);
                var latinTask = latinRecognizer.process(inputImage);
                var devTask = devanagariRecognizer.process(inputImage);

                // Run MobileCLIP2-S0 while ML Kit runs in parallel
                float[] imageEmbedding = runMobileClip(analysisBitmap);

                Tasks.await(Tasks.whenAllComplete(labelsTask, latinTask, devTask));

                JSArray labelsArray = new JSArray();
                if (labelsTask.isSuccessful() && labelsTask.getResult() != null) {
                    for (ImageLabel label : labelsTask.getResult()) {
                        JSObject item = new JSObject();
                        item.put("text", label.getText());
                        item.put("confidence", label.getConfidence());
                        item.put("index", label.getIndex());
                        labelsArray.put(item);
                    }
                }

                StringBuilder combinedText = new StringBuilder();
                if (latinTask.isSuccessful() && latinTask.getResult() != null) {
                    String latin = cleanText(latinTask.getResult().getText());
                    if (!latin.isEmpty()) {
                        combinedText.append(latin);
                    }
                }
                if (devTask.isSuccessful() && devTask.getResult() != null) {
                    String dev = cleanDevanagariText(devTask.getResult().getText());
                    if (!dev.isEmpty() && !combinedText.toString().contains(dev)) {
                        if (combinedText.length() > 0) combinedText.append(" ");
                        combinedText.append(dev);
                    }
                }

                String bestCategory = "";
                float bestScore = -1f;
                JSArray clipScoresArray = new JSArray();
                JSArray embeddingArray = new JSArray();

                if (imageEmbedding != null && !categoryEmbeddings.isEmpty()) {
                    for (float v : imageEmbedding) {
                        embeddingArray.put(Math.round(v * 100000f) / 100000.0);
                    }

                    int n = categoryEmbeddings.size();
String[] cats = new String[n];
float[] sims = new float[n];
int idx = 0;
for (Map.Entry<String, float[]> entry : categoryEmbeddings.entrySet()) {
    cats[idx] = entry.getKey();
    sims[idx] = dotProduct(imageEmbedding, entry.getValue());
    idx++;
}

for (int i = 0; i < n - 1; i++) {
    for (int j = i + 1; j < n; j++) {
        if (sims[j] > sims[i]) {
            float tmpSim = sims[i];
            sims[i] = sims[j];
            sims[j] = tmpSim;

            String tmpCat = cats[i];
            cats[i] = cats[j];
            cats[j] = tmpCat;
        }
    }
}

if (n > 0) {
    bestCategory = cats[0];
    bestScore = sims[0];
}
for (int i = 0; i < n; i++) {
    JSObject scoreObj = new JSObject();
    scoreObj.put("category", cats[i]);
    scoreObj.put("score", sims[i]);
    clipScoresArray.put(scoreObj);
}
                }

                JSObject ret = new JSObject();
                ret.put("labels", labelsArray);
                ret.put("extractedText", combinedText.toString());
                ret.put("width", origW);
                ret.put("height", origH);
                ret.put("isScreenshot", aspect >= 1.65f);
                ret.put("clipCategory", bestCategory);
                ret.put("clipConfidence", bestScore);
                ret.put("clipScores", clipScoresArray);
                ret.put("embedding", embeddingArray);
                call.resolve(ret);

            } catch (Exception e) {
                call.reject("SmartVision analysis failed: " + e.getMessage(), e);
            } finally {
                if (analysisBitmap != null && analysisBitmap != rawBitmap && !analysisBitmap.isRecycled()) {
                    analysisBitmap.recycle();
                }
                if (rawBitmap != null && !rawBitmap.isRecycled()) {
                    rawBitmap.recycle();
                }
            }
        });
    }

    private float[] runMobileClip(Bitmap bitmap) {
        if (clipSession == null || ortEnv == null) return null;
        Bitmap resized = null;
        try {
            resized = Bitmap.createScaledBitmap(bitmap, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE, true);
            int[] pixels = new int[CLIP_INPUT_SIZE * CLIP_INPUT_SIZE];
            resized.getPixels(pixels, 0, CLIP_INPUT_SIZE, 0, 0, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE);

            // NCHW float tensor normalized to [0.0, 1.0] (mean=0, std=1)
            FloatBuffer buffer = FloatBuffer.allocate(3 * CLIP_INPUT_SIZE * CLIP_INPUT_SIZE);
            int channelStride = CLIP_INPUT_SIZE * CLIP_INPUT_SIZE;
            float[] tensorData = buffer.array();

            for (int i = 0; i < channelStride; i++) {
                int argb = pixels[i];
                tensorData[i] = ((argb >> 16) & 0xFF) / 255.0f;
                tensorData[channelStride + i] = ((argb >> 8) & 0xFF) / 255.0f;
                tensorData[2 * channelStride + i] = (argb & 0xFF) / 255.0f;
            }

            long[] shape = new long[]{1, 3, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE};
            try (OnnxTensor inputTensor = OnnxTensor.createTensor(ortEnv, buffer, shape);
                 OrtSession.Result results = clipSession.run(Collections.singletonMap("image", inputTensor))) {
                float[][] output = (float[][]) results.get(0).getValue();
                return output[0];
            }
        } catch (Exception e) {
            Log.e(TAG, "MobileCLIP inference error: " + e.getMessage(), e);
            return null;
        } finally {
            if (resized != null && resized != bitmap && !resized.isRecycled()) {
                resized.recycle();
            }
        }
    }

    private float dotProduct(float[] a, float[] b) {
        int len = Math.min(a.length, b.length);
        float sum = 0f;
        for (int i = 0; i < len; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    private String cleanText(String raw) {
        if (raw == null) return "";
        String cleaned = raw.replaceAll("\\s+", " ").trim();
        return cleaned.length() >= 3 ? cleaned : "";
    }

    private String cleanDevanagariText(String raw) {
        if (raw == null) return "";
        String cleaned = raw.replaceAll("\\s+", " ").trim();
        String lettersOnly = cleaned.replaceAll("[^\\p{InDevanagari}]", "");
        return lettersOnly.length() >= 4 ? cleaned : "";
    }

    private Bitmap decodeDownsampledBitmap(String dataUrl, String imageUri, int maxDim) throws Exception {
        byte[] rawBytes = null;
        Uri parsedUri = null;

        if (dataUrl != null && !dataUrl.isEmpty()) {
            int commaIdx = dataUrl.indexOf(',');
            String base64Part = commaIdx >= 0 ? dataUrl.substring(commaIdx + 1) : dataUrl;
            rawBytes = Base64.decode(base64Part, Base64.DEFAULT);
        } else {
            parsedUri = Uri.parse(imageUri);
        }

        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        if (rawBytes != null) {
            BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.length, opts);
        } else {
            try (InputStream is = getContext().getContentResolver().openInputStream(parsedUri)) {
                BitmapFactory.decodeStream(is, null, opts);
            }
        }

        int inSampleSize = 1;
        int halfH = opts.outHeight / 2;
        int halfW = opts.outWidth / 2;
        while ((halfH / inSampleSize) >= maxDim && (halfW / inSampleSize) >= maxDim) {
            inSampleSize *= 2;
        }

        BitmapFactory.Options decodeOpts = new BitmapFactory.Options();
        decodeOpts.inSampleSize = inSampleSize;
        decodeOpts.inPreferredConfig = Bitmap.Config.ARGB_8888;

        if (rawBytes != null) {
            return BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.length, decodeOpts);
        } else {
            try (InputStream is = getContext().getContentResolver().openInputStream(parsedUri)) {
                return BitmapFactory.decodeStream(is, null, decodeOpts);
            }
        }
    }
}