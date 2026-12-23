package com.volleycut.nativeanalysis;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public final class PlayerPixelsTest {
    @Test public void acceptsOnlyLandscapeDisplayFramesAtOrAboveDetectorResolution() {
        for (int width : new int[]{224, 960, 1280, 1920, 3840}) {
            int height = width * 9 / 16;
            assertTrue(PlayerPixels.supports(width, height, 0));
            assertTrue(PlayerPixels.supports(width, height, 180));
            assertTrue(PlayerPixels.supports(height, width, 90));
            assertTrue(PlayerPixels.supports(height, width, 270));
            assertFalse(PlayerPixels.supports(width, height, 90));
            assertFalse(PlayerPixels.supports(height, width, 0));
        }
        assertFalse(PlayerPixels.supports(960, 540, 45));
        assertFalse(PlayerPixels.supports(1920, 1088, 0));
        assertFalse(PlayerPixels.supports(208, 117, 0));
        assertFalse(PlayerPixels.supports(0, 0, 0));
    }
}
