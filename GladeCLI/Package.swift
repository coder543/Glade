// swift-tools-version: 6.2
import PackageDescription
let package=Package(name:"GladeCLI",platforms:[.macOS("27.0")],products:[.executable(name:"glade",targets:["GladeCLI"])],dependencies:[
    .package(path:".."),.package(path:"../GladeTools")
],targets:[.executableTarget(name:"GladeCLI",dependencies:[.product(name:"Glade",package:"Glade"),.product(name:"GladeMOSS",package:"Glade"),.product(name:"GladeTools",package:"GladeTools")])])
