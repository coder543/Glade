#!/usr/bin/env python3
"""Reproduce the GladeDemo multiplatform Xcode project with Python's stdlib."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]; project=root/'GladeDemo.xcodeproj'; project.mkdir(exist_ok=True)
objects={}
def ident(name): return hashlib.sha1(name.encode()).hexdigest()[:24].upper()
class Raw(str): pass
def ref(name): return Raw(ident(name))
def add(key,isa,**values): objects[ident(key)]={'isa':isa,**values}
def fmt(v):
    if isinstance(v,Raw): return v
    if isinstance(v,dict): return '{\n'+'\n'.join(f'{fmt(k)} = {fmt(x)};' for k,x in v.items())+'\n}'
    if isinstance(v,list): return '('+','.join(fmt(x) for x in v)+')'
    if isinstance(v,int): return str(v)
    return json.dumps(v)
add('glade','XCLocalSwiftPackageReference',relativePath='..')
add('tools','XCLocalSwiftPackageReference',relativePath='../GladeTools')
# DEV OVERRIDE: local sibling checkout while hub v2 is unpushed. Revert to the
# remote URL pinned at the hub v2 revision before standalone Glade builds.
add('hub','XCLocalSwiftPackageReference',relativePath='../../SwiftModelHub')
add('mlx','XCRemoteSwiftPackageReference',repositoryURL='https://github.com/ml-explore/mlx-swift',requirement={'kind':'upToNextMajorVersion','minimumVersion':'0.32.3'})
links=[]; products=[]
for name,package in [('Glade','glade'),('GladeTools','tools'),('SwiftModelHub','hub'),('MLX','mlx')]:
    add(name,'XCSwiftPackageProductDependency',package=ref(package),productName=name)
    add(name+'-link','PBXBuildFile',productRef=ref(name)); links.append(ref(name+'-link')); products.append(ref(name))
add('app-product','PBXFileReference',explicitFileType='wrapper.application',includeInIndex=0,path='GladeDemo.app',sourceTree='BUILT_PRODUCTS_DIR')
add('app-files','PBXFileSystemSynchronizedRootGroup',path='App',sourceTree='<group>')
add('products','PBXGroup',name='Products',sourceTree='<group>',children=[ref('app-product')])
add('root','PBXGroup',sourceTree='<group>',children=[ref('app-files'),ref('products')])
for name,isa in [('sources','PBXSourcesBuildPhase'),('resources','PBXResourcesBuildPhase'),('frameworks','PBXFrameworksBuildPhase')]:
    add(name,isa,buildActionMask=2147483647,files=links if name=='frameworks' else [],runOnlyForDeploymentPostprocessing=0)
for config in ['Debug','Release']:
    add('app-'+config,'XCBuildConfiguration',name=config,buildSettings={
        'PRODUCT_NAME':'GladeDemo','PRODUCT_BUNDLE_IDENTIFIER':'zeropascals.GladeDemo','SWIFT_VERSION':'6.0','SWIFT_STRICT_CONCURRENCY':'complete',
        'CODE_SIGN_STYLE':'Automatic','CODE_SIGN_ENTITLEMENTS':'Configuration/GladeDemo-iOS.entitlements',
        'CODE_SIGN_ENTITLEMENTS[sdk=macosx*]':'Configuration/GladeDemo.entitlements','TARGETED_DEVICE_FAMILY':'1,2',
        'SUPPORTED_PLATFORMS':'iphoneos iphonesimulator macosx','SUPPORTS_MACCATALYST':'NO','MACOSX_DEPLOYMENT_TARGET':'27.0','IPHONEOS_DEPLOYMENT_TARGET':'27.0',
        'GENERATE_INFOPLIST_FILE':'YES','INFOPLIST_FILE':'Configuration/Info.plist','INFOPLIST_KEY_UILaunchScreen_Generation':'YES',
        'INFOPLIST_KEY_UIApplicationSceneManifest_Generation':'YES','INFOPLIST_KEY_UIApplicationSupportsIndirectInputEvents':'YES',
        'ASSETCATALOG_COMPILER_APPICON_NAME':'AppIcon','ASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME':'AccentColor',
        'MARKETING_VERSION':'1.0','CURRENT_PROJECT_VERSION':'1','LD_RUNPATH_SEARCH_PATHS':['$(inherited)','@executable_path/Frameworks'],
        'LD_RUNPATH_SEARCH_PATHS[sdk=macosx*]':['$(inherited)','@executable_path/../Frameworks'],
        'ENABLE_APP_SANDBOX':'YES','ENABLE_HARDENED_RUNTIME':'YES','ENABLE_RESOURCE_ACCESS_AUDIO_INPUT':'YES',
        'ENABLE_OUTGOING_NETWORK_CONNECTIONS':'YES','ENABLE_USER_SELECTED_FILES':'readonly'})
    add('project-'+config,'XCBuildConfiguration',name=config,buildSettings={
        'SDKROOT':'auto','ARCHS[sdk=macosx*]':'arm64','CLANG_ENABLE_MODULES':'YES','CLANG_ENABLE_OBJC_ARC':'YES','GCC_C_LANGUAGE_STANDARD':'gnu17',
        'SWIFT_OPTIMIZATION_LEVEL':'-Onone' if config=='Debug' else '-O','DEBUG_INFORMATION_FORMAT':'dwarf' if config=='Debug' else 'dwarf-with-dsym',
        'ENABLE_TESTABILITY':'YES' if config=='Debug' else 'NO','SWIFT_ACTIVE_COMPILATION_CONDITIONS':'DEBUG $(inherited)' if config=='Debug' else '$(inherited)',
        'ONLY_ACTIVE_ARCH':'YES' if config=='Debug' else 'NO'})
for name in ['app','project']:
    add(name+'-configs','XCConfigurationList',buildConfigurations=[ref(name+'-Debug'),ref(name+'-Release')],defaultConfigurationIsVisible=0,defaultConfigurationName='Release')
add('app','PBXNativeTarget',name='GladeDemo',productName='GladeDemo',productType='com.apple.product-type.application',productReference=ref('app-product'),
    buildConfigurationList=ref('app-configs'),buildPhases=[ref(x) for x in ['sources','frameworks','resources']],buildRules=[],dependencies=[],
    fileSystemSynchronizedGroups=[ref('app-files')],packageProductDependencies=products)
add('project','PBXProject',attributes={'BuildIndependentTargetsInParallel':'YES','LastUpgradeCheck':'2700'},buildConfigurationList=ref('project-configs'),
    compatibilityVersion='Xcode 16.0',developmentRegion='en',knownRegions=['en','Base'],mainGroup=ref('root'),productRefGroup=ref('products'),
    projectDirPath='',projectRoot='',preferredProjectObjectVersion=77,packageReferences=[ref('glade'),ref('tools'),ref('hub'),ref('mlx')],targets=[ref('app')])
(project/'project.pbxproj').write_text('// !$*UTF8*$!\n'+fmt({'archiveVersion':1,'classes':{},'objectVersion':77,'objects':{Raw(k):v for k,v in objects.items()},'rootObject':ref('project')})+'\n')
schemes=project/'xcshareddata/xcschemes'; schemes.mkdir(parents=True,exist_ok=True)
build=f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{ident("app")}" BuildableName="GladeDemo.app" BlueprintName="GladeDemo" ReferencedContainer="container:GladeDemo.xcodeproj"/>'
(schemes/'GladeDemo.xcscheme').write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="2700" version="1.7">
<BuildAction parallelizeBuildables="YES" buildImplicitDependencies="YES"><BuildActionEntries><BuildActionEntry buildForTesting="YES" buildForRunning="YES" buildForProfiling="YES" buildForArchiving="YES" buildForAnalyzing="YES">{build}</BuildActionEntry></BuildActionEntries></BuildAction>
<TestAction buildConfiguration="Debug" shouldUseLaunchSchemeArgsEnv="YES"><Testables/></TestAction>
<LaunchAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB" launchStyle="0" useCustomWorkingDirectory="NO" ignoresPersistentStateOnLaunch="NO" debugDocumentVersioning="YES"><BuildableProductRunnable runnableDebuggingMode="0">{build}</BuildableProductRunnable></LaunchAction>
<ProfileAction buildConfiguration="Release" shouldUseLaunchSchemeArgsEnv="YES" savedToolIdentifier="" useCustomWorkingDirectory="NO" debugDocumentVersioning="YES"><BuildableProductRunnable runnableDebuggingMode="0">{build}</BuildableProductRunnable></ProfileAction>
<AnalyzeAction buildConfiguration="Debug"/><ArchiveAction buildConfiguration="Release" revealArchiveInOrganizer="YES"/>
</Scheme>\n''')
