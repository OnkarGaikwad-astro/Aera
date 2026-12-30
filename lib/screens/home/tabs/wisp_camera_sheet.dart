import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:permission_handler/permission_handler.dart';

/// Full-screen Snapchat-style live camera preview for capturing a Wisp.
/// Returns the captured [XFile], or null if cancelled.
class WispCameraPage extends StatefulWidget {
  const WispCameraPage({super.key});

  @override
  State<WispCameraPage> createState() => _WispCameraPageState();
}

class _WispCameraPageState extends State<WispCameraPage> {
  final ImagePicker _picker = ImagePicker();
  List<CameraDescription> _cameras = const [];
  CameraController? _controller;
  int _cameraIdx = 0;
  bool _initializing = true;
  bool _capturing = false;
  bool _flashOn = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _initCameras();
  }

  Future<void> _initCameras() async {
    if (!kIsWeb) {
      final status = await Permission.camera.request();
      if (!status.isGranted) {
        if (!mounted) return;
        setState(() {
          _initializing = false;
          _error = 'Camera permission denied';
        });
        return;
      }
    }

    try {
      final cams = await availableCameras();
      if (cams.isEmpty) {
        if (!mounted) return;
        setState(() {
          _initializing = false;
          _error = 'No camera available on this device';
        });
        return;
      }
      _cameras = cams;
      // Prefer front camera for quick selfie-style Wisps, falling back to first.
      final backIdx = cams.indexWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
      );
      _cameraIdx = backIdx != -1 ? backIdx : 0;
      await _startController(_cameras[_cameraIdx]);
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _initializing = false;
        _error = 'Could not start camera preview';
      });
    }
  }

  Future<void> _startController(CameraDescription cam) async {
    final prev = _controller;
    _controller = null;
    await prev?.dispose();

    final ctrl = CameraController(
      cam,
      ResolutionPreset.high,
      enableAudio: false,
    );
    try {
      await ctrl.initialize();
      if (!mounted) {
        await ctrl.dispose();
        return;
      }
      setState(() {
        _controller = ctrl;
        _initializing = false;
        _error = null;
        _flashOn = false;
      });
    } catch (_) {
      await ctrl.dispose();
      if (!mounted) return;
      setState(() {
        _initializing = false;
        _error = 'Camera unavailable right now';
      });
    }
  }

  Future<void> _flipCamera() async {
    if (_cameras.length < 2) return;
    HapticFeedback.selectionClick();
    setState(() {
      _initializing = true;
      _cameraIdx = (_cameraIdx + 1) % _cameras.length;
    });
    await _startController(_cameras[_cameraIdx]);
  }

  Future<void> _toggleFlash() async {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    try {
      final next = !_flashOn;
      await ctrl.setFlashMode(next ? FlashMode.torch : FlashMode.off);
      if (mounted) setState(() => _flashOn = next);
    } catch (_) {}
  }

  Future<void> _capture() async {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized || _capturing) return;
    setState(() => _capturing = true);
    HapticFeedback.mediumImpact();
    try {
      final file = await ctrl.takePicture();
      if (mounted) Navigator.of(context).pop(file);
    } catch (_) {
      if (mounted) setState(() => _capturing = false);
    }
  }

  Future<void> _pickFromGallery() async {
    try {
      final file = await _picker.pickImage(
        source: ImageSource.gallery,
        maxWidth: 1080,
        maxHeight: 1920,
        imageQuality: 62,
      );
      if (file != null && mounted) {
        Navigator.of(context).pop(file);
      }
    } catch (_) {}
  }

  @override
  void dispose() {
    _controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _controller;
    final ready = ctrl != null && ctrl.value.isInitialized && !_initializing;

    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (ready)
            Center(
              child: ClipRect(
                child: OverflowBox(
                  alignment: Alignment.center,
                  child: FittedBox(
                    fit: BoxFit.cover,
                    child: SizedBox(
                      width: MediaQuery.sizeOf(context).width,
                      height: MediaQuery.sizeOf(context).width *
                          ctrl.value.aspectRatio,
                      child: CameraPreview(ctrl),
                    ),
                  ),
                ),
              ),
            )
          else if (_initializing)
            const Center(
              child: CircularProgressIndicator(color: Colors.white),
            )
          else
            Center(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 28),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Icon(
                      Icons.videocam_off_outlined,
                      size: 46,
                      color: Colors.white54,
                    ),
                    const SizedBox(height: 12),
                    Text(
                      _error ?? 'Camera unavailable',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.josefinSans(
                        color: Colors.white70,
                        fontSize: 16,
                      ),
                    ),
                    const SizedBox(height: 18),
                    ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(
                        backgroundColor: Colors.white,
                        foregroundColor: Colors.black,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      onPressed: _pickFromGallery,
                      icon: const Icon(Icons.photo_library_outlined, size: 18),
                      label: Text(
                        'Pick from Gallery',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),

          // Top bar
          SafeArea(
            child: Align(
              alignment: Alignment.topCenter,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                child: Row(
                  children: [
                    _CamCircleBtn(
                      icon: Icons.close_rounded,
                      onTap: () => Navigator.of(context).pop(),
                    ),
                    const Spacer(),
                    if (ready && !kIsWeb) ...[
                      _CamCircleBtn(
                        icon: _flashOn
                            ? Icons.flash_on_rounded
                            : Icons.flash_off_rounded,
                        onTap: _toggleFlash,
                      ),
                      const SizedBox(width: 10),
                    ],
                    if (_cameras.length > 1)
                      _CamCircleBtn(
                        icon: Icons.cameraswitch_rounded,
                        onTap: _flipCamera,
                      ),
                  ],
                ),
              ),
            ),
          ),

          // Bottom shutter bar
          SafeArea(
            child: Align(
              alignment: Alignment.bottomCenter,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(28, 0, 28, 26),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    _CamCircleBtn(
                      icon: Icons.photo_library_outlined,
                      size: 48,
                      onTap: _pickFromGallery,
                    ),
                    GestureDetector(
                      onTap: ready ? _capture : null,
                      child: AnimatedContainer(
                        duration: const Duration(milliseconds: 140),
                        width: 78,
                        height: 78,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: ready ? Colors.white : Colors.white38,
                            width: 4.5,
                          ),
                        ),
                        padding: const EdgeInsets.all(5),
                        child: Container(
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: _capturing
                                ? Colors.white54
                                : (ready
                                    ? Colors.white.withValues(alpha: 0.92)
                                    : Colors.white24),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 48),
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CamCircleBtn extends StatelessWidget {
  final IconData icon;
  final VoidCallback onTap;
  final double size;

  const _CamCircleBtn({
    required this.icon,
    required this.onTap,
    this.size = 42,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        width: size,
        height: size,
        decoration: BoxDecoration(
          color: Colors.black.withValues(alpha: 0.42),
          shape: BoxShape.circle,
        ),
        child: Icon(icon, color: Colors.white, size: size * 0.5),
      ),
    );
  }
}
