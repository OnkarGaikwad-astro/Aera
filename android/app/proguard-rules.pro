# Keep Flutter wrapper & JNI classes
-keep class io.flutter.app.** { *; }
-keep class io.flutter.plugin.** { *; }
-keep class io.flutter.util.** { *; }
-keep class io.flutter.view.** { *; }
-keep class io.flutter.** { *; }
-keep class io.flutter.plugins.** { *; }
-dontwarn io.flutter.embedding.**

# Keep MainActivity & Share Intent channel
-keep class com.example.aurex_messenger.MainActivity { *; }

# Keep Firebase / Google Play Services
-dontwarn com.google.firebase.**
-keepattributes *Annotation*

# Keep Agora & TFLite native JNI bindings if present
-keep class io.agora.** { *; }
-dontwarn io.agora.**
-keep class org.tensorflow.lite.** { *; }
-dontwarn org.tensorflow.lite.**
