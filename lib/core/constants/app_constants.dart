class AppConstants {
  AppConstants._();

  static const String appName = 'Aera';
  static const String secretMarker = '\u{E000}';
  static const String replyDelimiter = ' rpy ';
  static const String captionDelimiter = 'cpn';

  static const String supabaseUrl = 'https://qbppenfcbrszswmfmiop.supabase.co';
  static const String supabaseAnonKey =
      'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InFicHBlbmZjYnJzenN3bWZtaW9wIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjQ1NjYzOTUsImV4cCI6MjA4MDE0MjM5NX0.8AAc948zNLMgESdauFKmLVJvBUHXwHntFRAYRfEdoWw';
  static const String notificationServerUrl =
      'https://aera-notification.vercel.app/send';
  static const String aurexServerUrl =
      'https://aera-notification.vercel.app/aurex';
  static const String semanticSearchUrl =
      'https://aera-notification.vercel.app/search';
  static const String iceServersUrl =
      'https://aera-notification.vercel.app/ice-servers';

  static const String defaultAvatarUrl =
      'https://qbppenfcbrszswmfmiop.supabase.co/storage/v1/object/public/images/uploads/1771249136595.jpg';
  static const String aiAvatarUrl =
      'https://qbppenfcbrszswmfmiop.supabase.co/storage/v1/object/public/images/uploads/ai.png';

  static const String hiveBoxCache = 'cache';
  static const String hiveBoxMessages = 'messages';
  static const String hiveBoxTheme = 'isdark';
  static const String hiveBoxApiKeys = 'aurex_api';
  static const String hiveBoxOutbox = 'outbox';

  static const String notificationChannelId = 'high_importance_channel';
  static const String notificationChannelName = 'High Importance Notifications';
  static const String notificationChannelDesc =
      'This channel is used for urgent notifications.';

  static const String callChannelId = 'incoming_calls_channel';
  static const String callChannelName = 'Incoming Calls';
  static const String callChannelDesc =
      'Full-screen notifications for incoming voice calls.';
}
