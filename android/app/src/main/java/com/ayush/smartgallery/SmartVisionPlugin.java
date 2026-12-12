package com.ayush.smartgallery;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.util.Base64;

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
import com.google.mlkit.vision.text.Text;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.TextRecognizer;
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions;
import com.google.mlkit.vision.text.latin.TextRecognizerOptions;

import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

@CapacitorPlugin(name = "SmartVision")
public class SmartVisionPlugin extends Plugin {

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private ImageLabeler labeler;
    private TextRecognizer latinRecognizer;
    private TextRecognizer devanagariRecognizer;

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

                // Strip top 6% (status bar) and bottom 8% (nav bar) on tall phone screenshots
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

                JSObject ret = new JSObject();
                ret.put("labels", labelsArray);
                ret.put("extractedText", combinedText.toString());
                ret.put("width", origW);
                ret.put("height", origH);
                ret.put("isScreenshot", aspect >= 1.65f);
                call.resolve(ret);

            } catch (Exception e) {
                call.reject("ML Kit analysis failed: " + e.getMessage(), e);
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

    private String cleanText(String raw) {
        if (raw == null) return "";
        String cleaned = raw.replaceAll("\\s+", " ").trim();
        return cleaned.length() >= 3 ? cleaned : "";
    }

    // Filter out isolated 1-2 char Devanagari hallucinations triggered by circuit traces or icons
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