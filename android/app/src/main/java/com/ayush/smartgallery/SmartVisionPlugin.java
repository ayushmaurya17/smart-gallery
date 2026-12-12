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
                .setConfidenceThreshold(0.35f)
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
            Bitmap bitmap = null;
            try {
                bitmap = decodeDownsampledBitmap(dataUrl, imageUri, 512);
                if (bitmap == null) {
                    call.reject("Unable to decode image bitmap");
                    return;
                }

                InputImage inputImage = InputImage.fromBitmap(bitmap, 0);

                // Run ML Kit Image Labeling + Latin OCR + Devanagari OCR natively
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
                    Text latinResult = latinTask.getResult();
                    if (!latinResult.getText().trim().isEmpty()) {
                        combinedText.append(latinResult.getText().trim());
                    }
                }
                if (devTask.isSuccessful() && devTask.getResult() != null) {
                    String devText = devTask.getResult().getText().trim();
                    if (!devText.isEmpty() && !combinedText.toString().contains(devText)) {
                        if (combinedText.length() > 0) combinedText.append(" ");
                        combinedText.append(devText);
                    }
                }

                JSObject ret = new JSObject();
                ret.put("labels", labelsArray);
                ret.put("extractedText", combinedText.toString());
                ret.put("width", bitmap.getWidth());
                ret.put("height", bitmap.getHeight());
                call.resolve(ret);

            } catch (Exception e) {
                call.reject("ML Kit analysis failed: " + e.getMessage(), e);
            } finally {
                if (bitmap != null && !bitmap.isRecycled()) {
                    bitmap.recycle();
                }
            }
        });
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

        // First pass: bounds only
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

        // Second pass: actual subsampled decode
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