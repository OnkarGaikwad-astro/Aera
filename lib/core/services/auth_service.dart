import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/foundation.dart';
import 'package:google_sign_in/google_sign_in.dart';

class AuthService {
  AuthService._();
  static final AuthService instance = AuthService._();

  final FirebaseAuth _auth = FirebaseAuth.instance;
  final GoogleSignIn _googleSignIn = GoogleSignIn(scopes: ['email', 'profile']);

  User? get currentUser => _auth.currentUser;
  String? get currentEmail => _auth.currentUser?.email;
  String get currentDisplayName => _auth.currentUser?.displayName ?? 'Aera User';
  String get currentPhotoUrl =>
      _auth.currentUser?.photoURL ?? AppConstants.defaultAvatarUrl;
  bool get isLoggedIn => _auth.currentUser != null;

  Future<UserCredential?> signInWithGoogle() async {
    if (kIsWeb) {
      final provider = GoogleAuthProvider()
        ..addScope('email')
        ..addScope('profile');
      return _auth.signInWithPopup(provider);
    }
    final GoogleSignInAccount? googleUser = await _googleSignIn.signIn();
    if (googleUser == null) {
      // User cancelled the sign-in flow
      return null;
    }
    final GoogleSignInAuthentication googleAuth = await googleUser.authentication;
    final credential = GoogleAuthProvider.credential(
      accessToken: googleAuth.accessToken,
      idToken: googleAuth.idToken,
    );
    return _auth.signInWithCredential(credential);
  }

  Future<void> signOut() async {
    CallService.instance.stopListeningForIncomingCalls();
    await chatApi.removeCurrentDeviceFcmToken();
    try {
      await _googleSignIn.signOut();
    } catch (_) {}
    await _auth.signOut();
  }
}
