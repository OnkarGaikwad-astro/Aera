import 'package:aera/core/constants/app_colors.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class AboutDeveloperPage extends StatelessWidget {
  const AboutDeveloperPage({super.key});

  Future<void> _copyLink(
    BuildContext context,
    String label,
    String value,
  ) async {
    HapticFeedback.lightImpact();
    await Clipboard.setData(ClipboardData(text: value));
    if (!context.mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('$label copied: $value'),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  void _showMoreMenu(BuildContext context, AppThemeColors c) {
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (ctx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 14),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              ListTile(
                leading: Icon(
                  Icons.language_rounded,
                  color: c.isDark ? kPendingBubbleColor : kPrimaryVariant,
                ),
                title: Text(
                  'Copy Portfolio Link',
                  style: GoogleFonts.josefinSans(
                    color: c.textPrimary,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                subtitle: Text(
                  'https://astronkar.in',
                  style: GoogleFonts.spaceGrotesk(
                    color: c.textSecondary,
                    fontSize: 12,
                  ),
                ),
                onTap: () {
                  Navigator.pop(ctx);
                  _copyLink(context, 'Portfolio link', 'https://astronkar.in');
                },
              ),
              ListTile(
                leading: Icon(
                  Icons.email_outlined,
                  color: c.isDark ? kPendingBubbleColor : kPrimaryVariant,
                ),
                title: Text(
                  'Copy Developer Email',
                  style: GoogleFonts.josefinSans(
                    color: c.textPrimary,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                subtitle: Text(
                  'onkargaikwad3319@gmail.com',
                  style: GoogleFonts.spaceGrotesk(
                    color: c.textSecondary,
                    fontSize: 12,
                  ),
                ),
                onTap: () {
                  Navigator.pop(ctx);
                  _copyLink(
                    context,
                    'Developer email',
                    'onkargaikwad3319@gmail.com',
                  );
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    return Scaffold(
      backgroundColor: c.isDark ? kBackground : const Color(0xFFEEF3FA),
      appBar: AppBar(
        backgroundColor: c.appBar,
        foregroundColor: Colors.white,
        elevation: 0,
        scrolledUnderElevation: 0,
        bottom: appBarDivider(context),
        leading: IconButton(
          icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
          onPressed: () => Navigator.of(context).pop(),
        ),
        centerTitle: true,
        title: Text(
          'About Developer',
          style: GoogleFonts.josefinSans(
            fontSize: 18,
            fontWeight: FontWeight.w500,
          ),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.more_horiz_rounded, size: 22),
            onPressed: () => _showMoreMenu(context, c),
          ),
          const SizedBox(width: 4),
        ],
      ),
      body: SingleChildScrollView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 18),
        child: Column(
          children: [
            const SizedBox(height: 8),
            Center(
              child: Column(
                children: [
                  Container(
                    width: 104,
                    height: 104,
                    padding: const EdgeInsets.all(3),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(28),
                      border: Border.all(color: kPrimaryVariant, width: 2),
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(24),
                      child: Image.asset(
                        'assets/images/Onkar_Proff.png',
                        fit: BoxFit.cover,
                        errorBuilder: (_, __, ___) => Container(
                          color: c.surface,
                          child: Icon(
                            Icons.person_rounded,
                            size: 48,
                            color: c.textSecondary,
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  Text(
                    'Onkar Gaikwad',
                    style: GoogleFonts.josefinSans(
                      fontSize: 22,
                      fontWeight: FontWeight.w600,
                      color: c.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Developer · AI Student',
                    style: GoogleFonts.josefinSans(
                      fontSize: 14,
                      fontWeight: FontWeight.w500,
                      color: c.textSecondary,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 5,
                    ),
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: accent.withValues(alpha: 0.35)),
                    ),
                    child: Text(
                      'IIT Gandhinagar',
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: accent,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 24),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(18),
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: c.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'A little about me',
                    style: GoogleFonts.josefinSans(
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                      color: c.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    "Hey! I'm Onkar 👋\n\n"
                    "I'm an AI student at IIT Gandhinagar who loves building apps, experimenting with new technologies, and turning random ideas into actual projects.\n\n"
                    "I enjoy working with AI, mobile and web development, and sometimes spend way too much time trying to make things work exactly the way I imagined.\n\n"
                    "Most of my projects start with a simple idea and a \"let's see if I can build this\" mindset.\n\n"
                    "Thanks for using my app! ❤️",
                    style: GoogleFonts.josefinSans(
                      fontSize: 13.5,
                      height: 1.55,
                      color: c.textSecondary,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(18),
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: c.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Find me around the internet',
                    style: GoogleFonts.josefinSans(
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                      color: c.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 14),
                  Row(
                    children: [
                      Expanded(
                        child: _SocialButton(
                          icon: Icons.code_rounded,
                          label: 'GitHub',
                          onTap: () => _copyLink(
                            context,
                            'GitHub',
                            'https://github.com/OnkarGaikwad-astro',
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _SocialButton(
                          icon: Icons.language_rounded,
                          label: 'Portfolio',
                          onTap: () => _copyLink(
                            context,
                            'Portfolio',
                            'https://portfolio.astronkar.in',
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _SocialButton(
                          icon: Icons.work_outline_rounded,
                          label: 'LinkedIn',
                          onTap: () => _copyLink(
                            context,
                            'LinkedIn',
                            'https://www.linkedin.com/in/onk4r/',
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 28),
            Text(
              'Built with ❤️ and lots of debugging',
              style: GoogleFonts.josefinSans(
                fontSize: 12,
                color: c.textSecondary,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              'Aera · Version 1.0.0',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 11,
                color: kTextHint,
              ),
            ),
            const SizedBox(height: 20),
          ],
        ),
      ),
    );
  }
}

class _SocialButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;

  const _SocialButton({
    required this.icon,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Material(
      color: c.inputBg,
      borderRadius: BorderRadius.circular(14),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 14, horizontal: 8),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: c.border),
          ),
          child: Column(
            children: [
              Icon(
                icon,
                size: 20,
                color: c.isDark ? kPendingBubbleColor : kPrimaryVariant,
              ),
              const SizedBox(height: 6),
              Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 12.5,
                  fontWeight: FontWeight.w500,
                  color: c.textPrimary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
