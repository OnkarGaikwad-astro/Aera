import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/screens/home/home_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

class BioSetupPage extends StatefulWidget {
  final VoidCallback toggleTheme;
  final String initialBio;

  const BioSetupPage({
    super.key,
    required this.toggleTheme,
    this.initialBio = '',
  });

  @override
  State<BioSetupPage> createState() => _BioSetupPageState();
}

class _BioSetupPageState extends State<BioSetupPage> {
  static const int _maxBioLength = 120;
  static const List<String> _quickBios = [
    'Available to chat',
    'Exploring space & time',
    'In the middle of something',
    'Hey there! Using Aera',
  ];

  late final TextEditingController _bioController;
  bool _isSaving = false;

  @override
  void initState() {
    super.initState();
    _bioController = TextEditingController(text: widget.initialBio);
    _bioController.addListener(() {
      if (mounted) setState(() {});
    });
  }

  @override
  void dispose() {
    _bioController.dispose();
    super.dispose();
  }

  Future<void> _completeSetup({bool clearBio = false}) async {
    if (_isSaving) return;
    HapticFeedback.mediumImpact();
    setState(() => _isSaving = true);
    try {
      final bioToSave = clearBio ? '' : _bioController.text.trim();
      await chatApi.saveUser(bioToSave);
      chatApi.fetchApiKeys();
      chatApi.saveFcmToken();
      chatApi.subscribeGroups();
      chatApi.setOnline();
      if (!mounted) return;
      Navigator.pushAndRemoveUntil(
        context,
        PageRouteBuilder(
          transitionDuration: const Duration(milliseconds: 300),
          pageBuilder: (_, __, ___) =>
              MyHomePage(toggleTheme: widget.toggleTheme),
          transitionsBuilder: (_, animation, __, child) =>
              FadeTransition(opacity: animation, child: child),
        ),
        (_) => false,
      );
    } catch (e) {
      if (!mounted) return;
      setState(() => _isSaving = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not save profile: $e')),
      );
    }
  }

  void _applyQuickBio(String text) {
    HapticFeedback.selectionClick();
    _bioController.text = text;
    _bioController.selection = TextSelection.collapsed(offset: text.length);
  }

  @override
  Widget build(BuildContext context) {
    final name = AuthService.instance.currentDisplayName;
    final email = AuthService.instance.currentEmail ?? '';
    final photoUrl = AuthService.instance.currentPhotoUrl;
    final charCount = _bioController.text.length;

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Scaffold(
        backgroundColor: kBackground,
        body: SafeArea(
          child: LayoutBuilder(
            builder: (_, constraints) {
              return SingleChildScrollView(
                physics: const BouncingScrollPhysics(),
                padding: const EdgeInsets.symmetric(horizontal: 24),
                child: ConstrainedBox(
                  constraints: BoxConstraints(minHeight: constraints.maxHeight),
                  child: IntrinsicHeight(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        const SizedBox(height: 12),
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Text(
                              'Aera',
                              style: GoogleFonts.moiraiOne(
                                color: Colors.white,
                                fontSize: 30,
                                fontWeight: FontWeight.w700,
                                letterSpacing: 4,
                              ),
                            ),
                            TextButton(
                              onPressed: _isSaving
                                  ? null
                                  : () => _completeSetup(
                                        clearBio:
                                            _bioController.text.trim().isEmpty,
                                      ),
                              child: Text(
                                'Skip',
                                style: GoogleFonts.josefinSans(
                                  color: kAccent,
                                  fontSize: 15,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 20),
                        Center(
                          child: Container(
                            padding: const EdgeInsets.all(3),
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              border: Border.all(color: kAccent, width: 2),
                            ),
                            child: ClipOval(
                              child: Image.network(
                                photoUrl,
                                width: 88,
                                height: 88,
                                fit: BoxFit.cover,
                                errorBuilder: (_, __, ___) => Container(
                                  width: 88,
                                  height: 88,
                                  color: kSurface,
                                  child: const Icon(
                                    Icons.person_rounded,
                                    color: Colors.white70,
                                    size: 42,
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 16),
                        Text(
                          name,
                          textAlign: TextAlign.center,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontSize: 24,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        if (email.isNotEmpty) ...[
                          const SizedBox(height: 4),
                          Text(
                            email,
                            textAlign: TextAlign.center,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.josefinSans(
                              color: kTextSecondary,
                              fontSize: 13,
                            ),
                          ),
                        ],
                        const SizedBox(height: 14),
                        Center(
                          child: LottieBuilder.asset(
                            'assets/lotties/rocket_launch.json',
                            height: 105,
                          ),
                        ),
                        const SizedBox(height: 14),
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Text(
                              'Your Bio',
                              style: GoogleFonts.josefinSans(
                                color: const Color(0xFFDCE6F5),
                                fontSize: 14.5,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                            Text(
                              '$charCount/$_maxBioLength',
                              style: GoogleFonts.josefinSans(
                                color: kTextSecondary,
                                fontSize: 12.5,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        TextField(
                          controller: _bioController,
                          cursorColor: kAccent,
                          maxLines: 4,
                          minLines: 3,
                          maxLength: _maxBioLength,
                          textCapitalization: TextCapitalization.sentences,
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontSize: 15,
                            height: 1.4,
                          ),
                          decoration: InputDecoration(
                            counterText: '',
                            hintText: 'Tell people a little about yourself...',
                            hintStyle: GoogleFonts.josefinSans(
                              color: kTextSecondary,
                              fontSize: 14,
                            ),
                            contentPadding: const EdgeInsets.all(16),
                            filled: true,
                            fillColor: kSurface,
                            enabledBorder: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(16),
                              borderSide: const BorderSide(color: kInputBorder),
                            ),
                            focusedBorder: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(16),
                              borderSide: const BorderSide(
                                color: kAccent,
                                width: 1.4,
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 14),
                        Wrap(
                          spacing: 8,
                          runSpacing: 8,
                          children: _quickBios.map((preset) {
                            final selected =
                                _bioController.text.trim() == preset;
                            return ActionChip(
                              backgroundColor: selected
                                  ? kAccent.withValues(alpha: 0.18)
                                  : kSurface,
                              side: BorderSide(
                                color: selected ? kAccent : kInputBorder,
                              ),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(20),
                              ),
                              label: Text(
                                preset,
                                style: GoogleFonts.josefinSans(
                                  color: selected
                                      ? kAccent
                                      : const Color(0xFFDCE6F5),
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                              onPressed: () => _applyQuickBio(preset),
                            );
                          }).toList(),
                        ),
                        const Spacer(),
                        const SizedBox(height: 24),
                        SizedBox(
                          height: 54,
                          child: ElevatedButton(
                            style: ElevatedButton.styleFrom(
                              backgroundColor: kAccent,
                              foregroundColor: kBackground,
                              elevation: 3,
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(16),
                              ),
                            ),
                            onPressed: _isSaving ? null : () => _completeSetup(),
                            child: _isSaving
                                ? const SizedBox(
                                    height: 20,
                                    width: 20,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2.2,
                                      color: kBackground,
                                    ),
                                  )
                                : Text(
                                    'Continue to Aera',
                                    style: GoogleFonts.josefinSans(
                                      color: kBackground,
                                      fontSize: 16,
                                      fontWeight: FontWeight.w700,
                                      letterSpacing: 0.5,
                                    ),
                                  ),
                          ),
                        ),
                        const SizedBox(height: 20),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }
}
