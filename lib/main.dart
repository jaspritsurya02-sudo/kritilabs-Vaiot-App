import 'dart:async';
import 'dart:math';
import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() => runApp(const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: PersonTrackerPage(),
    ));

class _Detection {
  final Rect box;
  final double score;
  _Detection(this.box, this.score);
}

class _ByteTrack {
  final int id;
  Rect box;
  double score;
  int missedFrames;
  int age;

  _ByteTrack({
    required this.id,
    required this.box,
    required this.score,
    this.missedFrames = 0,
    this.age = 1,
  });

  Rect predict() => box;

  void update(Rect newBox, double newScore) {
    box = newBox;
    score = newScore;
    missedFrames = 0;
    age++;
  }
}

class _ByteTracker {
  final List<_ByteTrack> _tracks = [];
  int _nextId = 1;
  int totalUniqueCount = 0;

  double highThresh;
  final double lowThresh;
  final double matchIouThresh;
  final int maxMissedFrames;

  _ByteTracker({
    this.highThresh = 0.50,
    this.lowThresh = 0.25,
    this.matchIouThresh = 0.15,
    // Memory-la 25 frames irukum (Re-ID steady-ah irukka),
    // aana screen-la missedFrames == 0 mattum thaan draw aagum.
    this.maxMissedFrames = 25,
  });

  double _iou(Rect a, Rect b) {
    final interLeft = max(a.left, b.left);
    final interTop = max(a.top, b.top);
    final interRight = min(a.right, b.right);
    final interBottom = min(a.bottom, b.bottom);
    final interArea =
        max(0.0, interRight - interLeft) * max(0.0, interBottom - interTop);
    final unionArea = a.width * a.height + b.width * b.height - interArea;
    return unionArea <= 0 ? 0.0 : interArea / unionArea;
  }

  double _centerDist(Rect a, Rect b) {
    final dx = a.center.dx - b.center.dx;
    final dy = a.center.dy - b.center.dy;
    return sqrt(dx * dx + dy * dy);
  }

  // IoU kammiya irunthaalum center pakkathula iruntha match aagum
  double _matchScore(Rect trackBox, Rect detBox) {
    final iou = _iou(trackBox, detBox);
    if (iou >= matchIouThresh) return iou + 1.0; // Priority for IoU match
    final maxDim = max(trackBox.width, trackBox.height);
    final dist = _centerDist(trackBox, detBox);
    if (maxDim > 0 && dist < maxDim * 0.65) {
      return 1.0 - (dist / (maxDim * 0.65)); // Center-distance fallback
    }
    return -1.0;
  }

  List<_ByteTrack> update(List<_Detection> detections) {
    final highDets = <_Detection>[];
    final lowDets = <_Detection>[];

    for (final d in detections) {
      if (d.score >= highThresh) {
        highDets.add(d);
      } else if (d.score >= lowThresh) {
        lowDets.add(d);
      }
    }

    final predictedBoxes = _tracks.map((t) => t.predict()).toList();
    final matchedTrackIdx = <int>{};
    final matchedHighIdx = <int>{};

    // STAGE 1: High-Confidence Detections
    for (int d = 0; d < highDets.length; d++) {
      int bestT = -1;
      double bestScore = 0.0;
      for (int t = 0; t < _tracks.length; t++) {
        if (matchedTrackIdx.contains(t)) continue;
        final score = _matchScore(predictedBoxes[t], highDets[d].box);
        if (score > bestScore) {
          bestScore = score;
          bestT = t;
        }
      }
      if (bestT != -1) {
        _tracks[bestT].update(highDets[d].box, highDets[d].score);
        matchedTrackIdx.add(bestT);
        matchedHighIdx.add(d);
      }
    }

    // STAGE 2: Low-Confidence Detections
    for (int d = 0; d < lowDets.length; d++) {
      int bestT = -1;
      double bestScore = 0.0;
      for (int t = 0; t < _tracks.length; t++) {
        if (matchedTrackIdx.contains(t)) continue;
        final score = _matchScore(predictedBoxes[t], lowDets[d].box);
        if (score > bestScore) {
          bestScore = score;
          bestT = t;
        }
      }
      if (bestT != -1) {
        _tracks[bestT].update(lowDets[d].box, lowDets[d].score);
        matchedTrackIdx.add(bestT);
      }
    }

    // Missed frames
    for (int t = _tracks.length - 1; t >= 0; t--) {
      if (!matchedTrackIdx.contains(t)) {
        _tracks[t].missedFrames++;
        if (_tracks[t].missedFrames > maxMissedFrames) {
          _tracks.removeAt(t);
        }
      }
    }

    // New Tracks
    for (int d = 0; d < highDets.length; d++) {
      if (!matchedHighIdx.contains(d)) {
        _tracks.add(
          _ByteTrack(
            id: _nextId++,
            box: highDets[d].box,
            score: highDets[d].score,
          ),
        );
        totalUniqueCount++;
      }
    }

    return List.of(_tracks.where((t) => t.missedFrames == 0));
  }

  void reset() {
    _tracks.clear();
    _nextId = 1;
    totalUniqueCount = 0;
  }
}

class _PersonBoxPainter extends CustomPainter {
  final List<_ByteTrack> tracks;
  final double cameraAspectRatio;

  _PersonBoxPainter(this.tracks, {this.cameraAspectRatio = 0.75});

  @override
  void paint(Canvas canvas, Size size) {
    if (tracks.isEmpty) return;

    final screenRatio = size.width / size.height;
    double scaleX = size.width;
    double scaleY = size.height;
    double offsetX = 0;
    double offsetY = 0;

    if (screenRatio < cameraAspectRatio) {
      scaleY = size.height;
      scaleX = size.height * cameraAspectRatio;
      offsetX = (size.width - scaleX) / 2;
    } else {
      scaleX = size.width;
      scaleY = size.width / cameraAspectRatio;
      offsetY = (size.height - scaleY) / 2;
    }

    final boxPaint = Paint()
      ..color = Colors.greenAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    final bgPaint = Paint()..color = Colors.greenAccent;

    for (final track in tracks) {
      final rect = Rect.fromLTRB(
        offsetX + track.box.left * scaleX,
        offsetY + track.box.top * scaleY,
        offsetX + track.box.right * scaleX,
        offsetY + track.box.bottom * scaleY,
      );

      canvas.drawRect(rect, boxPaint);

      final confText = (track.score * 100).toStringAsFixed(0);
      final textPainter = TextPainter(
        text: TextSpan(
          text: 'ID: ${track.id}  $confText%',
          style: const TextStyle(
            color: Colors.black,
            fontSize: 14,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final labelRect = Rect.fromLTWH(
        max(0, rect.left),
        max(0, rect.top - textPainter.height - 6),
        textPainter.width + 10,
        textPainter.height + 4,
      );
      canvas.drawRect(labelRect, bgPaint);
      textPainter.paint(canvas, Offset(labelRect.left + 5, labelRect.top + 2));
    }
  }

  @override
  bool shouldRepaint(covariant _PersonBoxPainter oldDelegate) => true;
}

class PersonTrackerPage extends StatefulWidget {
  const PersonTrackerPage({super.key});

  @override
  State<PersonTrackerPage> createState() => _PersonTrackerPageState();
}

class _PersonTrackerPageState extends State<PersonTrackerPage> {
  final YOLOViewController _controller = YOLOViewController();
  final _ByteTracker _tracker = _ByteTracker();

  double _confidence = 0.50;
  double _iou = 0.50;
  int _activeCount = 0;
  int _totalUnique = 0;
  List<_ByteTrack> _activeTracks = [];
  Timer? _staleTimer;

  @override
  void initState() {
    super.initState();
    _controller.setShowOverlays(false);
    _tracker.highThresh = _confidence;
  }

  @override
  void dispose() {
    _staleTimer?.cancel();
    super.dispose();
  }

  void _resetStaleTimer() {
    _staleTimer?.cancel();
    _staleTimer = Timer(const Duration(milliseconds: 220), () {
      if (!mounted) return;
      // Tracker memory-a delete pannama, UI boxes-a mattum hide pannum
      if (_activeTracks.isNotEmpty || _activeCount != 0) {
        setState(() {
          _activeTracks = [];
          _activeCount = 0;
        });
      }
    });
  }

  void _onDetectionResult(List<YOLOResult> results) {
    final rawDets = <_Detection>[];

    for (final r in results) {
      if (r.className.toLowerCase() != 'person') continue;
      if (r.confidence < _confidence) continue;

      rawDets.add(_Detection(r.normalizedBox, r.confidence));
    }

    if (rawDets.isEmpty) {
      _staleTimer?.cancel();
      _tracker.update([]);
      if (!mounted) return;
      if (_activeTracks.isNotEmpty || _activeCount != 0) {
        setState(() {
          _activeTracks = [];
          _activeCount = 0;
        });
      }
      return;
    }

    _resetStaleTimer();

    rawDets.sort((a, b) =>
        (b.box.width * b.box.height).compareTo(a.box.width * a.box.height));
    final cleanDets = <_Detection>[];
    for (final det in rawDets) {
      bool isInsideAnother = false;
      for (final kept in cleanDets) {
        final interLeft = max(kept.box.left, det.box.left);
        final interTop = max(kept.box.top, det.box.top);
        final interRight = min(kept.box.right, det.box.right);
        final interBottom = min(kept.box.bottom, det.box.bottom);
        final interArea =
            max(0.0, interRight - interLeft) * max(0.0, interBottom - interTop);
        final boxArea = det.box.width * det.box.height;
        if (boxArea > 0 && (interArea / boxArea) > 0.55) {
          isInsideAnother = true;
          break;
        }
      }
      if (!isInsideAnother) {
        cleanDets.add(det);
      }
    }

    final tracks = _tracker.update(cleanDets);
    if (!mounted) return;
    setState(() {
      _activeTracks = tracks;
      _activeCount = tracks.length;
      _totalUnique = _tracker.totalUniqueCount;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          YOLOView(
            controller: _controller,
            modelPath: 'assets/models/yolo11n.tflite',
            task: YOLOTask.detect,
            onResult: _onDetectionResult,
          ),
          IgnorePointer(
            child: CustomPaint(
              painter: _PersonBoxPainter(_activeTracks),
            ),
          ),

          SafeArea(
            child: Align(
              alignment: Alignment.topCenter,
              child: Padding(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Align(
                      alignment: Alignment.centerLeft,
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.center,
                        children: [
                          Image.asset(
                            'assets/models/icon/app_icon.png',
                            width: 44,
                            height: 44,
                            fit: BoxFit.contain,
                            errorBuilder: (context, error, stackTrace) =>
                                const Icon(
                              Icons.videocam,
                              color: Colors.greenAccent,
                              size: 36,
                            ),
                          ),
                          const SizedBox(height: 2),
                          const Text(
                            'Kritilabs',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 13,
                              fontWeight: FontWeight.bold,
                              shadows: [
                                Shadow(blurRadius: 6, color: Colors.black)
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 8),
                    Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 12, vertical: 8),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.25),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: Colors.greenAccent.withValues(alpha: 0.55),
                          width: 1.0,
                        ),
                      ),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          const Text(
                            'PersonCount',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 12,
                              fontWeight: FontWeight.bold,
                              shadows: [
                                Shadow(blurRadius: 4, color: Colors.black)
                              ],
                            ),
                          ),
                          _countRow(
                              'Active', '$_activeCount', Colors.greenAccent),
                          _countRow('Total', '$_totalUnique', Colors.amber),
                          Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              GestureDetector(
                                onTap: () {
                                  _controller.switchCamera();
                                  _staleTimer?.cancel();
                                  _tracker.reset();
                                  setState(() {
                                    _activeTracks = [];
                                    _activeCount = 0;
                                    _totalUnique = 0;
                                  });
                                },
                                child: Container(
                                  padding: const EdgeInsets.all(6),
                                  decoration: BoxDecoration(
                                    color: Colors.white.withValues(alpha: 0.15),
                                    borderRadius: BorderRadius.circular(8),
                                  ),
                                  child: const Icon(
                                    Icons.cameraswitch,
                                    color: Colors.white,
                                    size: 16,
                                  ),
                                ),
                              ),
                              const SizedBox(width: 6),
                              GestureDetector(
                                onTap: () {
                                  _staleTimer?.cancel();
                                  _tracker.reset();
                                  setState(() {
                                    _activeTracks = [];
                                    _activeCount = 0;
                                    _totalUnique = 0;
                                  });
                                },
                                child: Container(
                                  padding: const EdgeInsets.all(6),
                                  decoration: BoxDecoration(
                                    color: Colors.white.withValues(alpha: 0.15),
                                    borderRadius: BorderRadius.circular(8),
                                  ),
                                  child: const Icon(
                                    Icons.refresh,
                                    color: Colors.white,
                                    size: 16,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),

          Positioned(
            left: 16,
            right: 16,
            bottom: 24,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                _sliderRow('Confidence', _confidence, 0.15, 0.90, (v) {
                  setState(() {
                    _confidence = v;
                    _tracker.highThresh = v;
                  });
                  _controller.setConfidenceThreshold(v);
                }),
                _sliderRow('IoU', _iou, 0.10, 0.90, (v) {
                  setState(() => _iou = v);
                  _controller.setIoUThreshold(v);
                }),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _countRow(String label, String value, Color color) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          '$label: ',
          style: const TextStyle(
            color: Colors.white,
            fontSize: 12,
            shadows: [Shadow(blurRadius: 4, color: Colors.black)],
          ),
        ),
        Text(
          value,
          style: TextStyle(
            color: color,
            fontSize: 15,
            fontWeight: FontWeight.bold,
            shadows: const [Shadow(blurRadius: 4, color: Colors.black)],
          ),
        ),
      ],
    );
  }

  Widget _sliderRow(
    String label,
    double value,
    double min,
    double max,
    ValueChanged<double> onChanged,
  ) {
    return Row(
      children: [
        SizedBox(
          width: 90,
          child: Text(
            '$label: ${value.toStringAsFixed(2)}',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
        ),
        Expanded(
          child: Slider(
            value: value,
            min: min,
            max: max,
            onChanged: onChanged,
          ),
        ),
      ],
    );
  }
}
