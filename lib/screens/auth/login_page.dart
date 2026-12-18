import 'dart:ui';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/screens/auth/bio_setup_page.dart';
import 'package:aera/screens/home/home_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

class LoginPage extends StatefulWidget {
  final VoidCallback toggleTheme;

  const LoginPage({super.key, required this.toggleTheme});

  @override
  State<LoginPage> createState() => _LoginPageState();
}

class _LoginPageState extends State<LoginPage> {
  @override
  void initState() {
    super.initState();
    Future.microtask(() {
      if (!mounted) return;
      if (AuthService.instance.isLoggedIn) {
        Navigator.pushReplacement(
          context,
          MaterialPageRoute(
            builder: (_) => MyHomePage(toggleTheme: widget.toggleTheme),
          ),
        );
      }
    });
  }

  void _showSigningInDialog(String text) {
    showGeneralDialog<void>(
      context: context,
      barrierDismissible: false,
      barrierLabel: 'Signing in',
      barrierColor: Colors.black.withValues(alpha: 0.52),
      transitionDuration: const Duration(milliseconds: 220),
      pageBuilder: (_, __, ___) => PopScope(
        canPop: false,
        child: BackdropFilter(
          filter: ImageFilter.blur(sigmaX: 6, sigmaY: 6),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(minWidth: 236),
              child: Container(
                decoration: BoxDecoration(
                  gradient: const LinearGradient(
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                    colors: [kPrimary, kSurface],
                  ),
                  borderRadius: BorderRadius.circular(18),
                  border: Border.all(color: kDivider, width: 1.1),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withValues(alpha: 0.45),
                      blurRadius: 24,
                      offset: const Offset(0, 12),
                    ),
                  ],
                ),
                padding: const EdgeInsets.symmetric(
                  horizontal: 24,
                  vertical: 14,
                ),
                child: Material(
                  color: Colors.transparent,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      SizedBox(
                        width: 44,
                        height: 44,
                        child: LottieBuilder.asset(
                          'assets/lotties/Multiple_circles.json',
                        ),
                      ),
                      const SizedBox(width: 16),
                      Text(
                        text,
                        style: GoogleFonts.josefinSans(
                          fontSize: 16,
                          color: kTextPrimary,
                          fontWeight: FontWeight.w500,
                          letterSpacing: 0.3,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
      transitionBuilder: (_, animation, __, child) {
        final curved = CurvedAnimation(
          parent: animation,
          curve: Curves.easeOutCubic,
        );
        return FadeTransition(
          opacity: curved,
          child: ScaleTransition(
            scale: Tween<double>(begin: 0.96, end: 1.0).animate(curved),
            child: child,
          ),
        );
      },
    );
  }

  Future<void> _handleGoogleSignIn() async {
    HapticFeedback.selectionClick();
    _showSigningInDialog('Signing in...');
    try {
      final credential = await AuthService.instance.signInWithGoogle();
      if (!mounted) return;
      Navigator.pop(context); // close loading dialog

      if (credential?.user != null) {
        String existingBio = '';
        final email = credential!.user!.email;
        if (email != null) {
          final existing = await chatApi.getUser(email);
          existingBio = existing?['bio']?.toString() ?? '';
        }
        if (!mounted) return;
        Navigator.pushReplacement(
          context,
          PageRouteBuilder(
            transitionDuration: const Duration(milliseconds: 320),
            pageBuilder: (_, __, ___) => BioSetupPage(
              toggleTheme: widget.toggleTheme,
              initialBio: existingBio,
            ),
            transitionsBuilder: (_, animation, __, child) => FadeTransition(
              opacity: animation,
              child: SlideTransition(
                position: Tween<Offset>(
                  begin: const Offset(0.04, 0),
                  end: Offset.zero,
                ).animate(
                  CurvedAnimation(parent: animation, curve: Curves.easeOutCubic),
                ),
                child: child,
              ),
            ),
          ),
        );
      }
    } catch (e) {
      if (!mounted) return;
      Navigator.pop(context);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Sign-in failed: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: kBackground,
      body: SafeArea(
        child: LayoutBuilder(
          builder: (_, constraints) {
            return SingleChildScrollView(
              physics: const BouncingScrollPhysics(),
              padding: const EdgeInsets.symmetric(horizontal: 26),
              child: ConstrainedBox(
                constraints: BoxConstraints(
                  minHeight: constraints.maxHeight,
                ),
                child: IntrinsicHeight(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      const SizedBox(height: 44),
                      Text(
                        'Welcome to',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.josefinSans(
                          color: const Color(0xFFB8CCE8),
                          fontSize: 18,
                          fontWeight: FontWeight.w400,
                          letterSpacing: 1.5,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        'Aera',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.moiraiOne(
                          color: Colors.white,
                          fontSize: 52,
                          fontWeight: FontWeight.w500,
                          letterSpacing: 12,
                        ),
                      ),
                      const Spacer(),
                      Center(
                        child: LottieBuilder.asset(
                          'assets/lotties/Astronaut.json',
                          height: 230,
                        ),
                      ),
                      const Spacer(),
                      _buildSignInButton(),
                      const SizedBox(height: 28),
                      Text(
                        'Across Space 🚀 & Time',
                        textAlign: TextAlign.center,
                        style: GoogleFonts.exo2(
                          color: const Color(0xFFDCE6F5),
                          fontSize: 13.5,
                          letterSpacing: 0.8,
                        ),
                      ),
                      const SizedBox(height: 16),
                      Align(
                        alignment: Alignment.centerRight,
                        child: Text(
                          'Made with ❤️ By Onkar',
                          style: GoogleFonts.josefinSans(
                            fontSize: 11,
                            color: kTextSecondary,
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _buildSignInButton() {
    return Material(
      key: const ValueKey('signin_btn'),
      color: Colors.white,
      borderRadius: BorderRadius.circular(16),
      elevation: 4,
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        splashColor: kPrimaryVariant.withValues(alpha: 0.14),
        onTap: _handleGoogleSignIn,
        child: SizedBox(
          height: 54,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Image.asset(
                'assets/images/google_logo_cloud.png',
                height: 36,
              ),
              const SizedBox(width: 12),
              Text(
                'Sign in with Google',
                style: GoogleFonts.josefinSans(
                  color: kBackground,
                  fontSize: 16,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.4,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
