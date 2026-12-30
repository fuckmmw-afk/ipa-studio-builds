#import <Foundation/Foundation.h>
#import "Fuse.h"
/// AVFoundation throws Objective-C exceptions on unsupported RAW settings, Swift cannot catch them. Returns the reason or nil.
NSString * _Nullable Attempt(void (NS_NOESCAPE ^ _Nonnull block)(void));
