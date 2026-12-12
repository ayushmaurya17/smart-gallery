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
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.genai.llminference.GraphOptions;
import com.google.mediapipe.tasks.genai.llminference.LlmInference;
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession;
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

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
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
    private static final int VLM_INPUT_SIZE = 448;
    private static final String VLM_MODEL_FILENAME = "gemma-3n-E2B-it-int4.task";

    private static final String VLM_CLASSIFICATION_PROMPT =
            "Classify this image into EXACTLY ONE category from this list: " +
            "Vehicles, Fashion, Shoes, Glasses, Gadgets, Health & Meds, Food, Travel, Books, " +
            "AI & Code, People, Info & Receipts, Home & Decor, Other.\n" +
            "Rules:\n" +
            "- Focus ONLY on the primary physical product, object, or subject shown.\n" +
            "- If this is a shopping app screenshot (Amazon, Myntra, Flipkart, BikeWale, etc.), ignore UI buttons, Q&A chips, ads, and ratings.\n" +
            "- Respond ONLY with valid JSON and no extra text:\n" +
            "{\"category\":\"<exact category>\",\"subject\":\"<short 2-5 word title>\",\"confidence\":0.95}";

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private ImageLabeler labeler;
    private TextRecognizer latinRecognizer;
    private TextRecognizer devanagariRecognizer;

    private OrtEnvironment ortEnv;
    private OrtSession clipSession;
    private final Map<String, float[]> categoryEmbeddings = new HashMap<>();

    private LlmInference vlmInference;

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
    public void getVlmModelStatus(PluginCall call) {
        File modelFile = getVlmModelFile();
        boolean exists = modelFile.exists() && modelFile.length() > 100_000_000L; // >100 MB valid check
        JSObject ret = new JSObject();
        ret.put("ready", exists);
        ret.put("loaded", vlmInference != null);
        ret.put("path", modelFile.getAbsolutePath());
        ret.put("sizeBytes", modelFile.exists() ? modelFile.length() : 0L);
        call.resolve(ret);
    }

    @PluginMethod
    public void downloadVlmModel(PluginCall call) {
        String downloadUrl = call.getString("url");
        if (downloadUrl == null || downloadUrl.isEmpty()) {
            call.reject("Missing model download url");
            return;
        }

        executor.execute(() -> {
            File targetFile = getVlmModelFile();
            File tempFile = new File(targetFile.getParentFile(), VLM_MODEL_FILENAME + ".part");
            HttpURLConnection conn = null;
            try {
                if (targetFile.getParentFile() != null && !targetFile.getParentFile().exists()) {
                    targetFile.getParentFile().mkdirs();
                }

                long existingBytes = tempFile.exists() ? tempFile.length() : 0L;
                URL url = new URL(downloadUrl);
                conn = (HttpURLConnection) url.openConnection();
                conn.setConnectTimeout(15000);
                conn.setReadTimeout(30000);
                conn.setInstanceFollowRedirects(true);
                if (existingBytes > 0) {
                    conn.setRequestProperty("Range", "bytes=" + existingBytes + "-");
                }
                conn.connect();

                int code = conn.getResponseCode();
                boolean append = (code == HttpURLConnection.HTTP_PARTIAL);
                if (!append) {
                    existingBytes = 0L;
                }

                long contentLength = conn.getContentLengthLong();
                long totalBytes = contentLength > 0 ? existingBytes + contentLength : -1L;

                try (InputStream in = conn.getInputStream();
                     FileOutputStream out = new FileOutputStream(tempFile, append)) {
                    byte[] buffer = new byte[65536];
                    long downloaded = existingBytes;
                    int bytesRead;
                    int lastPercent = -1;

                    while ((bytesRead = in.read(buffer)) != -1) {
                        out.write(buffer, 0, bytesRead);
                        downloaded += bytesRead;

                        if (totalBytes > 0) {
                            int percent = (int) ((downloaded * 100L) / totalBytes);
                            if (percent != lastPercent) {
                                lastPercent = percent;
                                JSObject progress = new JSObject();
                                progress.put("percent", percent);
                                progress.put("downloadedBytes", downloaded);
                                progress.put("totalBytes", totalBytes);
                                notifyListeners("vlmDownloadProgress", progress);
                            }
                        }
                    }
                    out.flush();
                }

                if (targetFile.exists()) {
                    targetFile.delete();
                }
                if (!tempFile.renameTo(targetFile)) {
                    call.reject("Failed to finalize downloaded model file");
                    return;
                }

                JSObject ret = new JSObject();
                ret.put("ready", true);
                ret.put("path", targetFile.getAbsolutePath());
                ret.put("sizeBytes", targetFile.length());
                call.resolve(ret);

            } catch (Exception e) {
                Log.e(TAG, "VLM model download failed: " + e.getMessage(), e);
                call.reject("VLM model download failed: " + e.getMessage(), e);
            } finally {
                if (conn != null) {
                    conn.disconnect();
                }
            }
        });
    }

    @PluginMethod
    public void classifyWithVlm(PluginCall call) {
        String dataUrl = call.getString("dataUrl");
        String imageUri = call.getString("uri");

        if ((dataUrl == null || dataUrl.isEmpty()) && (imageUri == null || imageUri.isEmpty())) {
            call.reject("Missing dataUrl or uri");
            return;
        }

        executor.execute(() -> {
            Bitmap rawBitmap = null;
            Bitmap croppedBitmap = null;
            Bitmap vlmBitmap = null;
            MPImage mpImage = null;
            LlmInferenceSession session = null;

            try {
                ensureVlmLoaded();

                rawBitmap = decodeDownsampledBitmap(dataUrl, imageUri, 640);
                if (rawBitmap == null) {
                    call.reject("Unable to decode image bitmap");
                    return;
                }

                int origW = rawBitmap.getWidth();
                int origH = rawBitmap.getHeight();
                float aspect = (float) origH / Math.max(1, origW);

                // Trim e-commerce app search bar (top 14%) and nav/Q&A chips (bottom 12%) on tall screenshots
                if (aspect >= 1.65f && origH > 160) {
                    int topCrop = Math.round(origH * 0.14f);
                    int bottomCrop = Math.round(origH * 0.12f);
                    int croppedH = Math.max(64, origH - topCrop - bottomCrop);
                    croppedBitmap = Bitmap.createBitmap(rawBitmap, 0, topCrop, origW, croppedH);
                } else {
                    croppedBitmap = rawBitmap;
                }

                vlmBitmap = Bitmap.createScaledBitmap(croppedBitmap, VLM_INPUT_SIZE, VLM_INPUT_SIZE, true);
                mpImage = new BitmapImageBuilder(vlmBitmap).build();

                LlmInferenceSession.LlmInferenceSessionOptions sessionOptions =
                        LlmInferenceSession.LlmInferenceSessionOptions.builder()
                                .setTopK(1)
                                .setTemperature(0.0f)
                                .setGraphOptions(GraphOptions.builder()
                                        .setEnableVisionModality(true)
                                        .build())
                                .build();

                session = LlmInferenceSession.createFromOptions(vlmInference, sessionOptions);
                session.addQueryChunk(VLM_CLASSIFICATION_PROMPT);
                session.addImage(mpImage);

                String rawResponse = session.generateResponse();
                JSONObject parsed = parseVlmJsonResponse(rawResponse);

                JSObject ret = new JSObject();
                ret.put("category", parsed.optString("category", "Other"));
                ret.put("subject", parsed.optString("subject", ""));
                ret.put("confidence", parsed.optDouble("confidence", 0.90));
                ret.put("rawResponse", rawResponse);
                call.resolve(ret);

            } catch (Exception e) {
                Log.e(TAG, "VLM classification failed: " + e.getMessage(), e);
                call.reject("VLM classification failed: " + e.getMessage(), e);
            } finally {
                if (session != null) {
                    try {
                        session.close();
                    } catch (Exception ignored) {}
                }
                if (mpImage != null) {
                    try {
                        mpImage.close();
                    } catch (Exception ignored) {}
                }
                if (vlmBitmap != null && vlmBitmap != croppedBitmap && !vlmBitmap.isRecycled()) {
                    vlmBitmap.recycle();
                }
                if (croppedBitmap != null && croppedBitmap != rawBitmap && !croppedBitmap.isRecycled()) {
                    croppedBitmap.recycle();
                }
                if (rawBitmap != null && !rawBitmap.isRecycled()) {
                    rawBitmap.recycle();
                }
            }
        });
    }

    @PluginMethod
    public void unloadVlm(PluginCall call) {
        executor.execute(() -> {
            if (vlmInference != null) {
                try {
                    vlmInference.close();
                } catch (Exception ignored) {}
                vlmInference = null;
            }
            JSObject ret = new JSObject();
            ret.put("unloaded", true);
            call.resolve(ret);
        });
    }

    private void ensureVlmLoaded() throws Exception {
        if (vlmInference != null) return;

        File modelFile = getVlmModelFile();
        if (!modelFile.exists() || modelFile.length() <= 100_000_000L) {
            throw new IllegalStateException("Local VLM model is not downloaded yet.");
        }

        LlmInference.LlmInferenceOptions options = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelFile.getAbsolutePath())
                .setMaxTokens(128)
                .setMaxNumImages(1)
                .build();

        vlmInference = LlmInference.createFromOptions(getContext(), options);
        Log.i(TAG, "Local MediaPipe VLM loaded from: " + modelFile.getAbsolutePath());
    }

    private JSONObject parseVlmJsonResponse(String raw) {
        try {
            if (raw == null) return new JSONObject();
            int start = raw.indexOf('{');
            int end = raw.lastIndexOf('}');
            if (start >= 0 && end > start) {
                return new JSONObject(raw.substring(start, end + 1));
            }
        } catch (Exception e) {
            Log.w(TAG, "Could not parse VLM JSON directly: " + raw);
        }
        JSONObject fallback = new JSONObject();
        try {
            fallback.put("category", "Other");
            fallback.put("subject", "");
            fallback.put("confidence", 0.5);
        } catch (Exception ignored) {}
        return fallback;
    }

    private File getVlmModelFile() {
        File modelsDir = new File(getContext().getFilesDir(), "models");
        return new File(modelsDir, VLM_MODEL_FILENAME);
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